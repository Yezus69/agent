import collections
import copy
import hashlib
import json
import math
import os
import shutil
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.agent import continuous, credit, goals as goal_learning, hands, player, point, two
from couch.agent.climb import Sense
from couch.agent.land import auc, pooled
from couch.agent.motor import Asks, Dyn, Flow, Foot, Head, Proposer, onehot
from couch.agent.policy import grow
from couch.agent.s2 import QUIET, Slots
from couch.agent.stub_learner import Point
from couch.agent.words import canon


def cpu_state(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, dict):
        return {k: cpu_state(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(cpu_state(v) for v in value)
    return copy.deepcopy(value)

def state_hash(value):
    digest = hashlib.sha256()
    def visit(x):
        if torch.is_tensor(x):
            visit((str(x.dtype), list(x.shape)))
            digest.update(x.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(x, np.ndarray):
            visit((str(x.dtype), list(x.shape)))
            digest.update(x.tobytes())
        elif isinstance(x, dict):
            for key in sorted(x, key=repr):
                visit(key)
                visit(x[key])
        elif isinstance(x, (tuple, list, set)):
            visit(len(x))
            for item in sorted(x, key=repr) if isinstance(x, set) else x:
                visit(item)
        else:
            digest.update(repr(x).encode() + b"\0")
    visit(value)
    return digest.hexdigest()


K, EVERY, EPS, EPS_FAIL, HINT, STALE, SMAX = 16, 10, 0.3, 0.5, 60, 100, 15
GAP, BACK, SLOTS, TURN, HELD, MEMORY, MATURE, PH, RING = 120, (150, 100, 50), 16, 15, 4, 18000, 1200, 1024, 64
HORIZONS, CHECK, BAR, BATCH, RATIO, CAPACITY, E, DROP, DECAY, SLACK = (10, 20, 30, 40, 50), 9000, 0.05, 64, 2, 400000, 64, 0.2, 1e-2, 0.02
MODEL, EFFORT, CALLS, SPACE, COOL, WAIT = "gpt-6.1-terra", "medium", 4, 1.0, 600.0, 60.0
REPLAN, PLOG, PCHECK = 3, 5, 3000
CONS = ("dx10", "dy10", "dx20", "dy20", "air10", "air20", "land10", "land20", "fade10", "fade20", "death20", "coin20", "star20")
NB, NX, NC, NG = 4, 808, 256, 256
WORKED = {"yes": 1.0, "partly": 0.5, "no": 0.0}
ENDED = {"time": "its time ran out", "faded": "the screen faded", "cut": "the camera cut to another view", "reset": "the game restarted", "died": "the screen faded and the body died",
         "arrival": "the screen faded and the body came out in another place"}
CADENCE = {"k": K, "every": EVERY, "eps": EPS, "eps_fail": EPS_FAIL, "hint_ticks": HINT, "hint_stale": STALE, "within_max": SMAX, "gap": GAP, "back": BACK, "turn": TURN, "held": HELD,
           "memory": MEMORY, "mature": MATURE, "horizons": HORIZONS, "check": CHECK, "bar": BAR, "batch": BATCH, "ratio": RATIO, "model": MODEL, "effort": EFFORT, "calls_in_flight": CALLS,
           "space_s": SPACE, "cool_s": COOL, "wait_s": WAIT, "reflect_s": 600.0, "replan": REPLAN, "point_check": PCHECK, "point": point.CONST}

PLAY = ("You play this game yourself, the way a person does on a couch: you watch the screen, remember what happened when you tried things, work out what "
        "the game wants and go and do it. Several of your bodies play the same game in parallel from the same power-on and share the NOTEBOOK above, your own "
        "memory of this game, written by you from your own play. Use everything you already know about games like this. You are shown 4 frames of THIS body in "
        "time order: 15 s ago, 10 s ago, 5 s ago and NOW (the last image), each the screen upscaled 2x. You never press buttons. Your body is a fast controller "
        "that chooses every button press 10 times a second by itself and never waits for you. Every second it tries one of several short movements, sometimes "
        "one at random to see what happens, and it learns which movements do what you ask from your grades and from your lines on what it actually did. At "
        "first it understands little of your words. plan: 1-3 steps for the next seconds, in order. Each step: do, what the body should do, in a few plain words "
        "about what is on screen (for example 'jump onto the low ledge ahead', 'walk through the open door', 'climb out of the water onto the bank'), never "
        "screen directions; done_when, what the screen will show when it is done; within_s, the seconds it may take (2-15); target, the name of the thing under "
        "things that the step goes to or acts on, written exactly as there, or an empty string when the step is not about going to something. Ask for small, "
        "concrete, visible steps the body can sometimes complete. hint_x and hint_y: optionally a point on the LAST image where the first step leads, in pixels "
        "of the ORIGINAL frame (half the position in the image you see; origin top left, x right, y down), or -1 and -1 for none; the body heads toward it for "
        "at most 6 s, as a hint only. things: 2-3 distinct things you can see on the LAST image, each with name, a few plain words that pick it out on the "
        "screen, and x and y, its centre in pixels of the ORIGINAL frame (as for the hint); put the things your steps go to or act on first, and name different "
        "things, not parts of one. The body learns from your names and points to find a named thing on the screen by itself; once it can, it steers toward the "
        "running step's target on every new frame, wherever the target has moved on the screen. grades: one for each step under STEPS TO GRADE. step: its "
        "number; worked: yes when it was done, partly when it got part of the way, no "
        "when it was not done or went wrong; at_s: how many seconds before the NOW frame it was done or went wrong, read from the four images (0-15); did: one "
        "line on what the character actually did during that step, the act first and then the outcome, for example 'ran forward, jumped and landed on the "
        "higher floor'. Grade only from what the images and the reports show. A step ends when its time runs out, or at a fade, a death, a camera cut or a "
        "restart; your new plan starts when the running step ends and replaces the steps not yet started. Your answer reaches the body about {lat} s after the "
        "NOW frame; if the screen fades, the camera cuts to another view or the game restarts after the NOW frame, your new plan is dropped, but your grades "
        "count. Under SKILLS is how each kind of step has gone so far, from your grades; under LAST PLANS are your recent plans for this body and what "
        "happened. You are asked again about every 12 s. where: where the body is now, in a few words. note: a sentence ONLY when you learned something "
        "durable about this game worth keeping in the NOTEBOOK (where a place leads, what a button does, a hazard, what worked), else an empty string. "
        "keep_frame: true when the NOW frame shows a place or thing worth remembering with the note. Answer JSON only.")


def schema():
    step = {"type": "object", "properties": {"do": {"type": "string"}, "done_when": {"type": "string"}, "within_s": {"type": "integer"}, "target": {"type": "string"}},
            "required": ["do", "done_when", "within_s", "target"], "additionalProperties": False}
    thing = {"type": "object", "properties": {"name": {"type": "string"}, "x": {"type": "integer"}, "y": {"type": "integer"}}, "required": ["name", "x", "y"], "additionalProperties": False}
    grade = {"type": "object", "properties": {"step": {"type": "integer"}, "worked": {"type": "string", "enum": list(WORKED)}, "at_s": {"type": "number"}, "did": {"type": "string"}},
             "required": ["step", "worked", "at_s", "did"], "additionalProperties": False}
    return {"type": "object", "properties": {"where": {"type": "string"}, "grades": {"type": "array", "items": grade}, "plan": {"type": "array", "items": step}, "hint_x": {"type": "integer"},
                                            "hint_y": {"type": "integer"}, "things": {"type": "array", "items": thing}, "note": {"type": "string"}, "keep_frame": {"type": "boolean"}},
            "required": ["where", "grades", "plan", "hint_x", "hint_y", "things", "note", "keep_frame"], "additionalProperties": False}


def parse(a, hw, offered=0):
    if not isinstance(a, dict) or not isinstance(a.get("plan"), list) or not isinstance(a.get("grades"), list):
        return None
    try:
        plan = [{"do": str(s["do"]).strip()[:120], "done_when": str(s.get("done_when", "")).strip()[:160], "within": int(min(SMAX, max(2, int(s.get("within_s") or 8))))}
                for s in a["plan"][:3] if isinstance(s, dict) and str(s.get("do", "")).strip()]
        grades = {}
        for g in a["grades"]:
            k = int(g["step"])
            if isinstance(g, dict) and 1 <= k <= offered and g.get("worked") in WORKED and k not in grades:
                grades[k] = {"worked": g["worked"], "at_s": float(min(15.0, max(0.0, float(g.get("at_s") or 0.0)))), "did": str(g.get("did", "")).strip()[:160]}
        x, y = int(a.get("hint_x", -1)), int(a.get("hint_y", -1))
        things, names = [], {}
        for o in a.get("things") or []:
            if not isinstance(o, dict):
                continue
            nm, px, py = str(o.get("name", "")).strip()[:60], o.get("x"), o.get("y")
            if not nm or canon(nm) in names or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in (px, py)) or not (0 <= px < hw[1] and 0 <= py < hw[0]):
                continue
            names[canon(nm)] = len(things)
            things.append({"name": nm, "x": float(px), "y": float(py)})
            if len(things) == 3:
                break
        for s, o in zip(plan, [o for o in a["plan"][:3] if isinstance(o, dict) and str(o.get("do", "")).strip()]):
            s["tk"] = names.get(canon(str(o.get("target") or "")), -1)
            s["target"] = things[s["tk"]]["name"] if s["tk"] >= 0 else ""
    except (KeyError, TypeError, ValueError, AttributeError):
        return None
    hint = (x, y) if 0 <= x < hw[1] and 0 <= y < hw[0] and plan else None
    return {"where": str(a.get("where", ""))[:200], "plan": plan, "grades": grades, "hint": hint, "things": things, "note": str(a.get("note", ""))[:200], "keep_frame": bool(a.get("keep_frame"))}


class Skills:
    def __init__(self, path):
        self.path, self.lock = Path(path), threading.Lock()
        self.rows = json.loads(self.path.read_text()) if self.path.exists() else []

    def find(self, do, add=True):
        w = player.Ledger.words(do)
        best, score = None, 0.6
        for r in self.rows:
            k = set(r["words"])
            j = len(w & k) / max(1, len(w | k))
            if j >= score:
                best, score = r, j
        if best is None and add:
            best = {"do": do, "words": sorted(w), "steps": 0, "yes": 0, "partly": 0, "no": 0, "secs": [], "last": None}
            self.rows.append(best)
        return best

    def event(self, do, worked, secs=None):
        with self.lock:
            r = self.find(do)
            r["steps"] += 1
            r[worked] += 1
            r["last"] = worked
            if worked == "yes" and secs is not None:
                r["secs"] = (r["secs"] + [round(float(secs), 1)])[-50:]

    def failed(self, do):
        with self.lock:
            r = self.find(do, add=False)
            return r is not None and r["last"] == "no"

    def text(self, k=12):
        with self.lock:
            rows = sorted(self.rows, key=lambda r: -r["steps"])[:k]
            return "".join(f"- '{r['do']}': {r['steps']} graded, yes {r['yes']}, partly {r['partly']}, no {r['no']}" + (f", median {np.median(r['secs']):.0f} s to done" if r["secs"] else "") + "\n"
                           for r in rows if r["steps"])

    def save(self):
        with self.lock:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.rows))
            os.replace(tmp, self.path)


class Commands(player.Thinker):
    def __init__(self, s2, brief, n, book, run, words, hw=(240, 320), read=False, **kw):
        super().__init__(s2, brief, n, [], book, run, hw, read, **kw)
        self.dir = Path(run) / "body"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.schema, self.words, self.embedder = schema(), words, ThreadPoolExecutor(1)
        self.goal_control = None
        self.skills = book.ledger = Skills(book.root / "skills.json")

    def text(self, i, t, running=None, grade=()):
        book = self.book
        head = f"{self.brief}\n\nNOTEBOOK (your own, shared by all your bodies):\n{book.text or '(empty: you have just started this game)'}\n\n"
        notes = "RECENT NOTES from your bodies, not yet merged into the notebook (oldest first):\n" + ("".join(f"- body {r['env']}" + ("" if self.read else f", {round((t - r['t']) / self.hz)} s ago") + f": {r['note']}\n" for r in book.recent()[-15:]) or "- none yet\n") + "\n"
        sk = self.skills.text()
        notes += ("SKILLS (all bodies; how each kind of step has gone so far, from your grades):\n" + sk + "\n") if sk else ""
        last = "LAST PLANS for this body (oldest first):\n" + ("".join(f"- {round((t - d['t']) / self.hz)} s ago, at {d['where']}: {d['what']}; body: {'; '.join(d['reports']) or 'nothing yet'}\n" for d in self.last[i]) or "- none yet\n")
        last += "".join(f"- {x}\n" for x in self.notices[i])
        g = "STEPS TO GRADE (ended since your last answer; times are seconds before the NOW frame):\n" + ("".join(
            f"{k + 1}. '{s['do']}' (done when: {s['done_when']}), ran from {max(0, round((t - s['start']) / self.hz))} s to {max(0, round((t - s['end']) / self.hz))} s before NOW; ended: {ENDED[s['why']]}\n"
            for k, s in enumerate(grade)) or "- none\n")
        now = f"NOW: {running}.\n" if running else "NOW: no step is running; the body follows its own reflex.\n"
        goal = book.assign[i] if i < len(book.assign) and book.assign[i] else "none assigned yet: follow the notebook's OBJECTIVES"
        return (head + notes + last + "\n" + g + now + f"\nYou are body {i} of {self.n}. Game time for this body: {round(t / self.hz)} s since power-on. OBJECTIVE FOR THIS BODY (from your last notebook rewrite): {goal}\n\n"
                + (PLAY.format(lat=self.lat()) if self.goal_control is None else PLAY.format(lat=self.lat()).replace("LAST image", "fourth navigation image").replace("(the last image)", "(the fourth navigation image)") + "\n" + goal_learning.PROMPT))

    def ask(self, i, t, frames, running=None, grade=()):
        if not self.free():
            return False
        slot = self.slots.take() if self.slots is not None else None
        if self.slots is not None and slot is None:
            self.counts["no_slot"] += 1
            return False
        text, key = self.text(i, t, running, grade), f"play:{i}:{t}"
        self.notices[i] = []
        self.disk.submit(player.jlog, self.dir / "prompts.jsonl", {"key": key, "t": int(t), "body": int(i), "text": text, "grade": [s["id"] for s in grade]})
        images = list(frames) + (self.goal_control.images(grade) if self.goal_control is not None else [])
        fut = self.s2.ask(text, images, schema=self.schema, effort=self.effort, key=key, scale=2, model=self.model, cap=self.cap, timeout=self.wait)
        if slot is not None:
            fut.add_done_callback(lambda f, s=slot: self.slots.give(s))
        out = Future()
        fut.add_done_callback(lambda f, o=out, m=len(grade): self.later(f, o, m))
        self.fut[i], self.asked[i], self.started = (int(t), frames[-1], time.time(), out, list(grade)), t, time.time()
        self.counts["asked"] += 1
        return True

    def later(self, f, out, offered):
        try:
            self.embedder.submit(self.ready, f, out, offered)
        except RuntimeError:
            out.set_result((None, None))

    def ready(self, f, out, offered):
        raw = a = None
        try:
            raw = f.result()
            a = parse(raw, self.hw, offered)
            if self.goal_control is not None:
                a = goal_learning.attach(a, raw)
            if a is not None:
                dids = [g for g in a["grades"].values() if g["did"]]
                texts = [s["do"] for s in a["plan"]] + [g["did"] for g in dids] + [o["name"] for o in a["things"]]
                ids = self.words.ids(texts) if texts else []
                for s, k in zip(a["plan"], ids):
                    s["c"] = k
                for g, k in zip(dids, ids[len(a["plan"]):]):
                    g["d"] = k
                for o, k in zip(a["things"], ids[len(a["plan"]) + len(dids):]):
                    o["c"] = k
                for s in a["plan"]:
                    s["tc"] = a["things"][s["tk"]]["c"] if s["tk"] >= 0 else -1
        except Exception as e:
            a = None
            raw = raw if raw is not None else {"error": repr(e)[:200]}
        out.set_result((raw, a))

    def describe(self, a):
        if not a["plan"]:
            return "no plan"
        return " ".join(f"{k + 1}) '{s['do']}' (done when: {s['done_when']}; {s['within']} s" + (f"; target: {s['target']}" if s.get("target") else "") + ")" for k, s in enumerate(a["plan"])) + (
            f", hint ({a['hint'][0]}, {a['hint'][1]})" if a["hint"] else "")

    def __call__(self, t):
        out = []
        for i in range(self.n):
            f = self.fut[i]
            if f is None or not f[3].done():
                continue
            self.fut[i] = None
            raw, a = f[3].result()
            self.ages.append(t - f[0])
            self.secs.append(time.time() - f[2])
            self.counts["answered" if a else "failed"] += 1
            if a is None:
                self.notices[i].append("your previous answer did not arrive")
            else:
                self.did += 1
                a |= {"did": self.did, "asked": f[0], "landed": int(t), "frame": f[1], "offered": f[4]}
                self.last[i].append({"did": self.did, "t": f[0], "where": a["where"], "what": self.describe(a), "expect": a["plan"][0]["done_when"] if a["plan"] else "", "reports": []})
                if not self.read and a["note"]:
                    self.disk.submit(self.book.note, i, f[0], a["note"], f[1] if a["keep_frame"] else None)
            self.disk.submit(player.jlog, self.dir / "answers.jsonl", {"body": int(i), "asked": f[0], "landed": int(t), "secs": round(self.secs[-1], 2), "answer": raw, "did": a["did"] if a else None})
            out.append((i, f[0], a))
        w = self.s2.weekly if self.s2.weekly is not None else self.weekly
        if self.cap is not None and w is not None and w >= self.cap and not self.capped:
            self.capped = True
            self.disk.submit(player.jlog, self.dir / "meter.jsonl", {"time": round(time.time(), 1), "weekly": w, "stop": "cap", "t": int(t)})
        if not self.read:
            self.reflect()
        return out

    def stop(self):
        super().stop()
        self.embedder.shutdown(wait=False)


class MLP(nn.Module):
    def __init__(self, i, o, hid=256, drop=DROP, zero=True):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(i, hid), nn.GELU(), nn.Dropout(drop), nn.Linear(hid, hid), nn.GELU(), nn.Dropout(drop), nn.Linear(hid, o))
        if zero:
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x)


class Heads(nn.Module):
    def __init__(self):
        super().__init__()
        self.C, self.V = MLP(NX, len(CONS)), MLP(256 + NC, 1)
        self.fR, self.gR, self.fA, self.gA = MLP(NX, E, zero=False), MLP(NG + 1, E, zero=False), MLP(NX, E, zero=False), MLP(NC, E, zero=False)
        self.register_buffer("rbar", torch.zeros(1, E))
        self.register_buffer("abar", torch.zeros(1, E))

    @staticmethod
    def centre(e, bar, train):
        if not train:
            return e - bar
        m = e.mean(0, keepdim=True)
        with torch.no_grad():
            bar.mul_(0.99).add_(0.01 * m.detach())
        return e - m

    def q(self, x, c, train=False):
        u = self.centre(self.gA(c), self.abar, train)
        return (self.fA(x) * u[:, None]).sum(-1) / math.sqrt(E)

    def v(self, h0, c):
        return self.V(torch.cat([h0, c], -1))[..., 0]

    def r(self, x, g, hz, train=False):
        u = self.centre(self.gR(torch.cat([g, hz[:, None]], -1)), self.rbar, train)
        return (self.fR(x) * u[:, None]).sum(-1) / math.sqrt(E)

    def consequences(self, x):
        early, late = self.C(x).unbind(-2)
        mask = torch.tensor([name.endswith("10") for name in CONS], device=x.device)
        return torch.where(mask, early, late)


def closs(o, y):
    m = ~torch.isnan(y)
    yb = torch.nan_to_num(y)
    l = torch.where(m[:, :NB], F.smooth_l1_loss(o[:, :NB], yb[:, :NB], reduction="none"), 0).sum() / m[:, :NB].sum().clamp_min(1)
    return l + torch.where(m[:, NB:], F.binary_cross_entropy_with_logits(o[:, NB:], yb[:, NB:], reduction="none"), 0).sum() / m[:, NB:].sum().clamp_min(1)


def const(mu, n, dev):
    mu = np.nan_to_num(np.asarray(mu, np.float64))
    o = np.concatenate([mu[:NB], np.log(np.clip(mu[NB:], 1e-4, 1 - 1e-4) / (1 - np.clip(mu[NB:], 1e-4, 1 - 1e-4)))])
    return torch.as_tensor(np.tile(o, (n, 1)), dtype=torch.float32, device=dev)


def summary(futs, factors):
    g = int(round(math.sqrt(factors[0])))
    c = futs[..., 0]
    s = torch.stack([(c % g - g // 2).float() / (g // 2), (c // g - g // 2).float() / (g // 2)], -1)
    x = torch.cat([s, futs[..., 1:].float()], -1)
    return torch.stack([part.mean(-2) for part in x.tensor_split(4, dim=-2)], -2).flatten(-2)


def feat(dyn, h0, futs):
    return torch.cat([pooled(dyn, h0, futs), summary(futs, dyn.factors)], -1)


def consequence_features(dyn, h0, futs):
    return torch.stack([feat(dyn, h0, futs[..., :end - 1, :]) for end in (10, 20)], -2)


def quads(tok):
    t = tok.float() / 64.0
    q = torch.stack([t[:, :8, :10].mean((1, 2)), t[:, :8, 10:].mean((1, 2)), t[:, 7:, :10].mean((1, 2)), t[:, 7:, 10:].mean((1, 2))], 1).flatten(1)
    return F.normalize(q, dim=-1)


def dec_dtype(nf):
    return np.dtype([("t", np.int32), ("body", np.int16), ("step", np.int32), ("held", np.bool_), ("xp", np.bool_), ("pick", np.int8), ("plan", np.int8), ("prop", np.float32), ("eps", np.float32),
                     ("w", np.float32), ("c", np.int32), ("h0", np.float16, 256), ("futs", np.int8, (K, 20, nf)), ("q", np.float16, K), ("exe", np.int8, (20, nf)), ("did", np.int32),
                     ("y", np.float32), ("cons", np.float32, len(CONS)), ("goals", np.float16, (len(HORIZONS), NG)), ("gmask", np.bool_, len(HORIZONS))])


def ipw(eps, prop):
    return (np.asarray(eps, np.float64) / K) / np.asarray(prop, np.float64)


def ranks(score, pick):
    return (score > score.gather(1, pick[:, None])).sum(1)


class Body(hands.Hands):
    def __init__(self, dyn, foot, flow, reflex, n, factors, device, hw=(240, 320), samples=256, seed=0, thinker=None, words=None, heads=None, learn=False, shuffle=False, run=None, buttons=(),
                 camera=(), train_device=None, lr=3e-4, yoke=None, meta=None, pstate=None, force=False, xp=(EPS, EPS_FAIL), replan=REPLAN):
        super().__init__(dyn, foot, flow, reflex, n, factors, device, hw, samples, 0.0, seed)
        yoke = str(Path(yoke).resolve()) if yoke else None
        self.th, self.words, self.learn, self.shuffle, self.buttons, self.meta, self.yoke = thinker, words, learn, shuffle, list(buttons), meta or {}, yoke
        self.cam = [1 + self.buttons.index(b) for b in camera if b in self.buttons]
        self.nf, self.DEC = len(factors), dec_dtype(len(factors))
        self.ctrl = (heads or Heads()).to(self.dev).eval()
        self.hlock, self.block, self.w, self.eps = threading.Lock(), threading.Lock(), 0.0, tuple(float(v) for v in xp)
        self.asks, self.sense = Asks(n, self.dev, hw), Sense(n, 0.1252)
        self.rng = np.random.default_rng(seed + 977)
        self.replay_rng = np.random.default_rng(seed + 978)
        self.saves, self.resume_rng, self.save_error, self.cold = collections.deque(), None, None, False
        self.config = {"n": n, "factors": list(factors), "hw": list(hw), "samples": samples, "think": thinker is not None, "words": words is not None,
                       "shuffle": shuffle, "buttons": list(buttons), "camera": list(camera), "xp": list(xp), "replan": replan, "force": force, "yoke": yoke,
                       "device": str(self.dev), "train_device": str(torch.device(train_device or device))}
        self.queue, self.step, self.ended, self.held = [[] for _ in range(n)], [None] * n, [[] for _ in range(n)], [None] * n
        self.steps_by, self.sid, self.hint_until = {}, 0, np.full(n, -1)
        self.fade_at, self.cut_at, self.reset_at, self.camt = (np.full(n, -10 ** 9) for _ in range(4))
        self.drun, self.dark0, self.dark, self.want = np.zeros(n, int), np.zeros(n, int), np.zeros(n, bool), np.zeros(n, bool)
        H, W = hw
        self.rf, self.rt = torch.zeros(SLOTS, n, H, W, 3, dtype=torch.uint8, device=self.dev), np.full((SLOTS, n), -1)
        self.ph = np.zeros((PH, n, self.nf), np.int64)
        self.buf, self.buf_t = np.tile(self.rest, (n, 20, 1)), np.full(n, -10 ** 9)
        self.r_foot, self.r_air, self.r_dark, self.r_hud, self.r_cut = np.zeros((RING, n, 2), np.float32), np.zeros((RING, n), bool), np.zeros((RING, n), bool), np.zeros((RING, n, 4), np.int16), np.zeros((RING, n), bool)
        self.r_goal = np.zeros((RING, n, NG), np.float16)
        self.hud = np.zeros((n, 4), np.int16)
        self.open, self.lastq = collections.deque(), None
        self.dir = Path(run) / "body" if run else None
        if self.dir is not None:
            self.dir.mkdir(parents=True, exist_ok=True)
        self.disk, self.counts = ThreadPoolExecutor(1), collections.Counter()
        self.data, self.ndata = np.zeros(CAPACITY if learn else 1, self.DEC), 0
        self.steps, self.loss, self.halt, self.thread, self.gates, self.next_check, self.curves = 0, {}, False, None, [], CHECK, []
        self.deaths, self.alive = 0, 0
        self.tdev = torch.device(train_device) if train_device else self.dev
        if learn:
            self.tdyn = copy.deepcopy(dyn).to(self.tdev).eval()
            self.live, self.base = copy.deepcopy(self.ctrl).to(self.tdev).train(), Heads().to(self.tdev).train()
            self.opt = torch.optim.AdamW(list(self.live.parameters()) + list(self.base.parameters()), lr, weight_decay=DECAY)
        self.used, self.above = collections.Counter(), collections.Counter()
        self.pt = point.Pointer(words, self.dev, self.tdev, shuffle, learn, seed, pstate, lambda r: self.log("things.jsonl", r)) if words is not None else None
        self.pw, self.force, self.next_pcheck, self.asktok, self.skey, self.rp = 0.0, force, PCHECK, [None] * n, np.full(n, -1), int(replan)
        if yoke and self.pt is not None:
            self.pt.cover = 0.0
        self.sg, self.scand, self.shave, self.sjump, self.son, self.closed = np.zeros((n, 2), np.float32), np.zeros((n, 2), np.float32), np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool)
        self.motor, self.ack_tick, self.ack_ok = None, -2, np.zeros(n, bool)
        self.consequence = None
        self.goal_control = None
        self.thinker_provider = None
        self.frozen_hash = None

    def enable_consequence(self, state=None):
        self.consequence = continuous.Online(self.dyn, self.n, self.dev, self.tdev, self.learn, state=state, shuffle=self.shuffle,
                                            archive=self.dir / "consequence" if self.dir is not None else None)
        if self.consequence.motion.control is not None:
            self.consequence.motion.enable(learn=self.learn, report=self.log)

    def acknowledge_intervals(self, tick, intervals):
        if self.consequence is not None:
            self.consequence.stream.acknowledge_intervals(tick, intervals)

    def enable_motor(self, state=None):
        if self.rp != 3:
            raise ValueError("motor credit requires 3-tick replanning and records 1/2/3/9-pad horizons")
        devices = sorted({d.index if d.index is not None else torch.cuda.current_device() for d in (self.dev, self.tdev) if d.type == "cuda"})
        with torch.random.fork_rng(devices=devices):
            self.motor = credit.Learner(self.ctrl.C, self.tdyn if self.learn else self.dyn, self.nf, self.dev, self.tdev, self.learn, state=state)

    def acknowledge(self, tick, pad, continuous):
        pad = np.asarray(pad, np.int64)
        self.ack_tick, self.ack_ok = int(tick), np.asarray(continuous, bool).copy()
        self.last = pad.copy()
        self.ph[tick % PH] = pad
        for row in self.open:
            offset = tick - row["t"] - 1
            if 0 <= offset < 20:
                row["exe"][offset] = pad[row["body"]]

    def motor_begin(self, i, t, h0, staged, planned, randomized=False, pick=0, prop=1.0):
        if self.motor is None or self.step[i] is None or not self.son[i]:
            return
        error = (self.sg[i] - self.foot3[i, -1, :2].cpu().numpy()) / 100
        self.motor.windows.begin(t, i, self.step[i]["id"], h0, error, staged, planned, randomized, pick, prop)
        self.motor.windows.pending[-1]["valid"] = bool(self.foot3[i, -1, 2] > 0.5 and not self.dark[i])
        if not self.motor.windows.pending[-1]["valid"]:
            self.motor.windows.pending[-1]["reason"] |= 4

    def motor_observe(self, t, cuts):
        if self.motor is None:
            return
        foot = self.foot3[:, -1].cpu().numpy()
        targets = np.array([s["id"] if s is not None else -1 for s in self.step])
        visible = self.son & (foot[:, 2] > 0.5) & ~self.dark & ~cuts
        valid = self.ack_ok & (self.ack_tick == t - 1)
        for row in self.motor.windows.observe(t, self.last, valid, targets, (self.sg - foot[:, :2]) / 100, visible, self.reset):
            if not self.motor.sensor_validated:
                row["valid"], row["reason"] = False, int(row["reason"]) | 64
            if self.dir is not None:
                self.disk.submit(two.append, self.dir / "motor_v1.bin", row.tobytes())
            if self.learn:
                with self.motor.lock:
                    self.motor.inbox.append(row)

    def log(self, name, row):
        if self.dir is not None:
            self.disk.submit(player.jlog, self.dir / name, row)

    @torch.no_grad()
    def observe(self, tok, thumb, hud, pad, first):
        if self.cold:
            first, self.cold = torch.ones(self.n, device=self.dev, dtype=torch.bool), False
        out = super().observe(tok, thumb, hud, pad, first)
        if self.consequence is not None and (self.learn or self.consequence.motion.control is not None):
            previous = self.ph[np.array([self.t - 2, self.t - 1]) % PH].transpose(1, 0, 2)
            self.consequence.observe_motion(self.t, thumb.cpu().numpy(), previous, self.next, self.reset)
            if self.learn:
                self.consequence.stream.observe(self.t, self.tok3.cpu().numpy(), previous, self.foot3.cpu().numpy(), self.reset)
        if pad is not None:
            actual = pad.detach().cpu().numpy() if torch.is_tensor(pad) else np.asarray(pad)
            self.last = np.where(np.asarray(first.cpu() if torch.is_tensor(first) else first)[:, None], self.rest, actual).copy()
        t, h = self.t, hud.cpu().numpy() if torch.is_tensor(hud) else np.asarray(hud)
        first = np.asarray(first.cpu() if torch.is_tensor(first) else first, bool)
        self.hud = h.astype(np.int16)
        self.dark = h[:, 0] == -1
        self.drun = np.where(self.dark, self.drun + 1, 0)
        self.dark0 = np.where(self.dark & (self.drun == 1), t, self.dark0)
        self.alive += int((~self.dark).sum())
        for i in np.flatnonzero(self.drun == 3):
            self.fade_at[i] = self.dark0[i]
            if self.step[i] is not None:
                self.end(i, int(self.dark0[i]), "faded")
            self.queue[i] = []
        for i in np.flatnonzero(first):
            self.reset_at[i], self.rt[:, i] = t, -1
            if self.step[i] is not None:
                self.end(i, t, "reset")
            self.queue[i], self.ended[i], self.hint_until[i], self.buf_t[i] = [], [], -1, -10 ** 9
            if self.held[i] is not None and self.th is not None:
                self.th.report(i, "dropped: the game restarted after the frames you saw", self.held[i][1]["did"])
            self.held[i] = None
        self.asks.void(first)
        self.r_goal[t % RING] = quads(torch.as_tensor(tok)).half().cpu().numpy()
        mt = torch.as_tensor(tok).float().mean((1, 2)).cpu().numpy()
        for e in self.sense.step(t, self.dark, h[:, 1], mt, first):
            i, a = e["body"], int(e["a"])
            self.counts["fade_" + e["kind"]] += 1
            if e["kind"] == "death":
                self.deaths += 1
            if e["gameover"]:
                self.want[i] = True
            for d in self.open:
                if d["body"] == i and a - 20 <= d["t"] < a and math.isnan(d["cons"][10]):
                    d["cons"][10] = float(e["kind"] == "death")
            self.counts["fade_paid"] += int(bool(e.get("paid")))
            s = next((s for s in self.steps_by.values() if s["body"] == i and s.get("fade") == a and s.get("own") is None), None)
            if s is not None:
                s["own"] = "died" if e["kind"] == "death" else "arrival" if e["kind"] == "arrival" and (self.goal_control is not None or e.get("paid")) else "unread"
                self.settle(s)
            elif e["kind"] == "death" and self.th is not None:
                self.th.report(i, "then the body died")
            self.log("fades.jsonl", {k: (int(v) if isinstance(v, (np.integer, bool, np.bool_)) else v) for k, v in e.items()} | {"t": int(t)})
        return out

    def slot(self, i, tick):
        d = np.abs(self.rt[:, i] - tick)
        s = int(d.argmin())
        return s if self.rt[s, i] >= 0 and d[s] <= 9 and self.rt[s, i] >= self.reset_at[i] else None

    def carried(self, i, x, y):
        q = self.asks.map(i, x, y)
        if q is None:
            return None
        return q if 0 <= float(q[0]) < self.hw[1] and 0 <= float(q[1]) < self.hw[0] else None

    def answer(self, i, t, t0, a):
        if a is None:
            return
        self.counts["answer_seen"] += 1
        for k, g in a["grades"].items():
            s = self.steps_by.get(a["offered"][k - 1]["id"]) if k - 1 < len(a["offered"]) else None
            if s is not None and s.get("grade") is None:
                s["grade"] = g | {"ask": int(t0)}
                self.counts["graded_" + g["worked"]] += 1
                self.settle(s)
        why = next((w for at, w in ((self.fade_at[i], "the screen faded"), (self.cut_at[i], "the camera cut to another view"), (self.reset_at[i], "the game restarted")) if at > t0), None)
        row = {"body": int(i), "did": a["did"], "asked": int(t0), "applied": int(t), "steps": len(a["plan"]), "grades": len(a["grades"])}
        if why:
            self.th.report(i, f"plan dropped: {why} after the frames you saw", a["did"])
            self.counts["answer_void"] += 1
            return self.log("applied.jsonl", row | {"fate": "void", "why": why})
        if self.step[i] is not None or self.drun[i] > 0:
            self.held[i] = (t0, a)
            self.counts["answer_held"] += 1
            return self.log("applied.jsonl", row | {"fate": "held"})
        self.use(i, t, t0, a)

    def use(self, i, t, t0, a):
        if self.goal_control is not None:
            a = self.goal_control.use(i, t, t0, a)
        self.queue[i] = [dict(s, ask=int(t0), plan=a["did"], k=k, hint=a["hint"] if k == 0 else None) for k, s in enumerate(a["plan"])]
        self.counts["answer_plan" if a["plan"] else "answer_empty"] += 1
        self.log("applied.jsonl", {"body": int(i), "did": a["did"], "asked": int(t0), "applied": int(t), "fate": "plan" if a["plan"] else "empty", "steps": len(a["plan"])})
        if not a["plan"]:
            self.th.report(i, "no plan, so the body followed its own reflex", a["did"])

    def begin(self, i, t):
        s = self.queue[i].pop(0)
        self.sid += 1
        s |= {"id": self.sid, "body": int(i), "start": int(t), "end": None, "why": None, "grade": None, "own": None, "decisions": [],
              "eps": self.eps[1] if self.th is not None and self.th.skills.failed(s["do"]) else self.eps[0]}
        self.step[i], self.steps_by[self.sid] = s, s
        if self.goal_control is not None:
            self.goal_control.begin(i, t, s)
        self.counts["steps"] += 1
        if s["hint"] is not None and t - s["ask"] <= STALE:
            q = self.carried(i, *s["hint"])
            if q is not None:
                self.goal[i], self.has[i], self.edge[i], self.left[i], self.close[i] = q, True, -1, HINT, 0
                self.hint_until[i] = t + HINT
                self.counts["hint_used"] += 1
            else:
                self.counts["hint_lost"] += 1

    def end(self, i, t, why):
        s, self.step[i] = self.step[i], None
        s["end"], s["why"] = int(t), why
        if self.goal_control is not None:
            self.goal_control.end(i, t, s, why)
        if why == "faded":
            s["fade"] = int(t)
        if self.hint_until[i] >= 0:
            self.has[i], self.edge[i] = False, -1
        self.hint_until[i] = -1
        self.counts["end_" + why] += 1
        if why in ("time", "faded", "cut"):
            self.ended[i].append(s)
        self.th.report(i, f"step {s['k'] + 1} '{s['do']}' ran {round((t - s['start']) / 10)} s; {ENDED[why]}", s["plan"]) if self.th is not None else None
        if why == "reset":
            self.close_step(s, None)

    def settle(self, s):
        if self.goal_control is not None:
            if s.get("grade") is not None:
                self.goal_control.settle(s)
                self.close_step(s, None)
            return
        if s["end"] is None or s.get("final"):
            return
        own, g = s.get("own"), s.get("grade")
        if s["why"] == "faded" and own is None:
            return
        if own in ("died", "arrival"):
            y, at = (0.0 if own == "died" else 1.0), s["fade"] - 1
            if self.th is not None:
                self.th.report(s["body"], f"step {s['k'] + 1} '{s['do']}': {ENDED[own]}", s["plan"])
        elif g is not None:
            y, at = WORKED[g["worked"]], int(min(s["end"], max(s["start"], g["ask"] - round(g["at_s"] * 10))))
        else:
            return
        if self.th is not None and not self.th.read:
            self.th.skills.event(s["do"], g["worked"] if own not in ("died", "arrival") else ("yes" if y == 1.0 else "no"), (at - s["start"]) / 10)
        self.close_step(s, (y, at, g.get("d", -1) if g is not None else -1))

    def sweep(self, t):
        for s in list(self.steps_by.values()):
            if s["end"] is None:
                continue
            if s["why"] == "faded" and s.get("own") is None and t - s["fade"] > 300:
                s["own"] = "unread"
                self.settle(s)
            if not s.get("final") and t - s["end"] > MATURE:
                self.close_step(s, None)

    def close_step(self, s, lab):
        s["final"] = True
        hit = late = 0
        if lab is not None:
            y, at, did = lab
            for d in self.open:
                if d["step"] == s["id"]:
                    hit += 1
                    d["did"] = did
                    if d["t"] <= at:
                        d["y"] = y
            late = len(s["decisions"]) - hit
            self.counts["late_decisions"] += late
        self.log("steps.jsonl", {k: v for k, v in s.items() if k not in ("decisions",)} | {"n_decisions": len(s["decisions"]), "label": None if lab is None else {"y": lab[0], "at": int(lab[1]), "did_id": int(lab[2])}, "late": late})
        self.steps_by.pop(s["id"], None)

    @torch.no_grad()
    def act(self, h, z, goal, left):
        t, n = self.t, self.n
        if self.goal_control is not None:
            self.goal_control.frame(t)
        if self.th is not None and self.th.meterer is None:
            self.th.start()
        sent = self.next.copy()
        self.ph[t % PH] = sent
        prev = torch.as_tensor(np.stack([self.last, sent], 1), device=self.dev)
        gen = self.chunks.step().copy()
        if t % 10 == 0 and self.frames is not None:
            k = (t // 10) % SLOTS
            self.rf[k], self.rt[k] = self.frames, t
        moved, vis = self.flow.carry(torch.cat([self.goal[:, None], self.asks.pts], 1), self.tok3[:, 1], self.tok3[:, 2], prev)
        self.goal = moved[:, 0]
        self.asks.update(moved[:, 1:], vis[:, 1:])
        jump = (1 - F.cosine_similarity(self.tok3[:, 1].float().flatten(1), self.tok3[:, 2].float().flatten(1), dim=1)).cpu().numpy()
        cuts, self.lastjump = (self.lastjump > 0.35) & (jump < 0.15) & ~self.reset, jump
        if self.cam:
            self.camt[sent[:, self.cam].any(1)] = t
        view = cuts & (t - self.camt > TURN)
        self.cut_at[view] = t
        self.counts["cuts"] += int(cuts.sum())
        self.counts["cuts_turn"] += int((cuts & ~view).sum())
        f3 = self.foot3[:, -1].cpu().numpy()
        r = t % RING
        self.r_foot[r], self.r_air[r], self.r_dark[r], self.r_hud[r], self.r_cut[r] = f3[:, :2], f3[:, 4] > 0.5, self.dark, self.hud, view
        for i in range(n):
            s = self.step[i]
            if view[i]:
                self.queue[i] = []
            if s is not None and view[i]:
                self.end(i, t, "cut")
            elif s is not None and t - s["start"] >= s["within"] * 10:
                self.end(i, t, "time")
        if self.th is not None:
            for i, t0, a in self.th(t):
                self.things(i, t0, a)
                self.answer(i, t, t0, a)
        for i in range(n):
            if self.step[i] is None and self.held[i] is not None and self.drun[i] == 0:
                held, self.held[i] = self.held[i], None
                self.answer(i, t, *held)
            if self.step[i] is None and self.queue[i] and self.drun[i] == 0:
                self.begin(i, t)
            if self.hint_until[i] >= 0 and t >= self.hint_until[i]:
                self.hint_until[i], self.has[i] = -1, False
        if t % 10 == 0:
            self.sweep(t)
        self.steer(t)
        self.motor_observe(t, cuts)
        hinted = self.hint_until >= 0
        self.has &= ~(cuts & (self.edge < 0) & ~hinted)
        self.pointer.tok3 = self.tok3
        for i, out in enumerate(self.pointer(self.t, ~self.has & ~hinted, ~hinted)):
            if out is not None and not hinted[i]:
                self.aim(i, out)
        self.fhist = torch.cat([self.fhist[:, 1:], self.foot3[:, -1, None, :2]], 1)
        mv = (self.fhist[:, -1] - self.fhist[:, 0]).norm(dim=-1).cpu().numpy()
        last_gap, self.gap = self.gap, (self.goal - self.foot3[:, -1, :2]).norm(dim=-1).cpu().numpy()
        airborne = f3[:, 4] > 0.5
        near = self.has & (((self.gap < 12) & ~airborne & (np.abs(self.gap - last_gap) < 4)) | ((self.gap < 40) & (mv < 3) & (self.left <= 180)))
        for i in np.flatnonzero(self.has & (self.edge >= 0)):
            self.goal[i] = self.rim[self.edge[i]]
        self.close = np.where(near, self.close + 1, 0)
        self.left -= self.has
        done = self.has & ((self.close >= 3) | (self.left <= 0))
        self.counts["arrived"] += int((done & (self.close >= 3)).sum())
        self.has &= ~done
        self.edge[~self.has] = -1
        self.hint_until[~self.has] = -1
        new = gen.copy()
        run = (t - self.buf_t > 0) & (t - self.buf_t < EVERY)
        new[run] = self.buf[run, t - self.buf_t[run]]
        if self.consequence is not None and self.consequence.motion.control is not None:
            self.motion_decide(t, new, gen)
        else:
            self.replan(t, prev, new)
            due = [i for i in range(n) if (t - i) % EVERY == 0 and self.drun[i] == 0]
            if due:
                self.decide(due, t, prev, new)
        self.counts["steer_exec"] += int((self.closed & (t - self.buf_t < self.rp)).sum())
        if self.goal_control is None:
            self.label(t)
        if self.th is not None and not self.th.capped:
            self.ask(t)
        if self.th is not None and self.th.capped and self.dir is not None and not (self.dir.parent / "STOP").exists():
            (self.dir.parent / "STOP").touch()
        self.planned = self.has | self.son
        self.src, self.xp = np.where(self.planned, 1, 3).astype(np.uint8), np.ones(n, bool)
        self.counts["ticks"] += n
        self.last, self.next, self.t = sent, new, t + 1
        return Point(torch.as_tensor(sent, device=self.dev), torch.zeros(n, device=self.dev))

    def motion_decide(self, tick, new, fallback):
        candidates = self.chunks.gseq(self.n, K, self.dev).cpu().numpy()
        candidates[:, 0] = fallback[:, None]
        for i in range(self.n):
            choice = self.consequence.motion.steer(i, tick, candidates[i], self.eps[0] if self.learn else 0., self.rng)
            if choice is not None:
                new[i] = candidates[i, choice, 0]
                self.counts["motion_choices"] += 1
                self.counts["motion_changed"] += int(choice != 0)

    def decide(self, idx, t, prev, new):
        dev, B = self.dev, len(idx)
        hp = [i for i in idx if self.has[i] or self.son[i]]
        planned = {}
        if hp:
            for i in hp:
                self.plan.best[i] = None
            goals = torch.where(torch.as_tensor(self.son[hp], device=dev)[:, None], torch.as_tensor(self.sg[hp], device=dev), self.goal[hp])
            self.plan(self.dyn, hp, self.tok3[hp], prev[hp], self.foot3[hp], goals)
            planned = {i: self.plan.best[i] for i in hp}
        futs = self.chunks.gseq(B, K, dev)
        for j, i in enumerate(idx):
            if i in planned:
                futs[j, 0] = planned[i]
        p = torch.cat([onehot(prev[idx, 0], self.dyn.factors), onehot(prev[idx, 1], self.dyn.factors)], -1)
        h0 = self.dyn.init(self.tok3[idx], p, self.foot3[idx])
        x = feat(self.dyn, h0, futs)
        cid = np.array([self.step[i]["c"] if self.step[i] is not None else -1 for i in idx])
        q = torch.zeros(B, K, device=dev)
        has_c = cid >= 0
        if has_c.any():
            c = self.words.vectors(cid[has_c].tolist()).to(dev)
            with self.hlock:
                q[torch.as_tensor(has_c, device=dev)] = self.ctrl.q(x[torch.as_tensor(has_c, device=dev)], c)
        qn = q.cpu().numpy()
        cpu = futs.to(torch.int8).cpu().numpy()
        motor_q = {}
        if self.motor is not None and self.motor.enabled and self.motor.sensor_validated:
            for j, i in enumerate(idx):
                if self.son[i]:
                    error = (torch.as_tensor(self.sg[i], device=dev) - self.foot3[i, -1, :2])[None] / 100
                    motor_q[i] = self.motor.scores(self.dyn, h0[j:j + 1], futs[j:j + 1], error, self.rp).cpu().numpy()[0]
        for j, i in enumerate(idx):
            s = self.step[i]
            visual_choice = False
            eps = s["eps"] if s is not None else self.eps[0]
            greedy = 0 if self.son[i] and i in planned else int(qn[j].argmax()) if self.w > 0 and cid[j] >= 0 else 0
            if self.motor is not None:
                greedy = 0
            if i in motor_q:
                greedy = int(motor_q[i].argmax())
            if self.consequence is not None:
                previous = torch.as_tensor(self.ph[np.array([t - 2, t - 1]) % PH, i], device=dev)
                choice = self.consequence.choose(i, self.tok3[i], previous, self.foot3[i], prev[i, 1], futs[j])
                if choice is not None:
                    greedy = choice
                    visual_choice = True
            xp = bool(self.rng.random() < eps)
            pick = int(self.rng.integers(K)) if xp else greedy
            prop = eps / K + (1 - eps) * (pick == greedy)
            self.buf[i], self.buf_t[i] = futs[j, pick].cpu().numpy(), t
            new[i] = self.buf[i, 0]
            d = {"t": int(t), "body": int(i), "step": s["id"] if s is not None else -1, "held": i % HELD == HELD - 1, "xp": xp, "pick": pick, "plan": 0 if i in planned else -1, "prop": prop, "eps": eps,
                 "w": self.w, "c": int(cid[j]), "h0": h0[j].half().cpu().numpy(), "futs": cpu[j], "q": qn[j].astype(np.float16), "did": -1, "y": -1.0, "cons": np.full(len(CONS), np.nan, np.float32),
                 "goals": np.zeros((len(HORIZONS), NG), np.float16), "gmask": np.zeros(len(HORIZONS), bool), "reset": int(self.reset_at[i]), "exe": np.zeros((20, self.nf), np.int8)}
            if self.goal_control is None:
                self.open.append(d)
            self.motor_begin(i, t, d["h0"], prev[i, 1].cpu().numpy(), cpu[j, pick], xp, pick, prop)
            self.closed[i] = bool(self.son[i] and not xp and ((pick == 0 and i in planned) or i in motor_q))
            if visual_choice:
                self.closed[i] = False
            if self.son[i]:
                self.counts["steer_decisions"] += 1
                self.log("steered.jsonl", {"kind": "decision", "t": int(t), "body": int(i), "step": d["step"], "xp": xp, "pick": pick, "loop": bool(self.closed[i]), "goal": [round(float(v), 1) for v in self.sg[i]],
                                           "pads": cpu[j, pick, :self.rp].tolist()})
            if s is not None:
                s["decisions"].append(int(t))
            self.counts["decisions"] += 1
            self.counts["experiments"] += int(xp)
            self.counts["decisions_step"] += int(s is not None)
        self.lastq = (idx, qn)

    def things(self, i, t0, a):
        at, self.asktok[i] = self.asktok[i], None
        if a is None or self.pt is None or not a["things"]:
            return
        if at is None or at[0] != t0:
            self.counts["things_untimed"] += 1
            return
        rows = [{"x": o["x"], "y": o["y"], "c": int(o["c"]), "did": int(a["did"]), "body": int(i), "t": int(t0), "name": o["name"]} for o in a["things"] if o.get("c", -1) >= 0]
        if not rows:
            return
        self.log("things.jsonl", {"kind": "answer", "body": int(i), "t": int(t0), "did": int(a["did"]), "landed": int(a["landed"]), "held": bool(i % HELD == HELD - 1), "things": rows})
        self.counts["things"] += len(rows)
        if self.learn and self.goal_control is None:
            self.pt.add(at[1], rows)

    def steer(self, t):
        self.son[:] = False
        if self.pt is None:
            return
        tg = [i for i in range(self.n) if self.step[i] is not None and self.step[i].get("tc", -1) >= 0 and self.drun[i] == 0]
        live = self.force or self.pw > 0
        idx = tg if live else [i for i in tg if (t - i) % PLOG == 0]
        self.counts["target_ticks"] += len(tg)
        if not idx:
            return
        xy, mass = self.pt.infer(self.tok3[idx, 2], [self.step[i]["tc"] for i in idx])
        xy, mass, thr = xy.cpu().numpy(), mass.cpu().numpy(), 0.0 if self.force else self.pt.thr
        for j, i in enumerate(idx):
            s, e = self.step[i], xy[j]
            if not live:
                self.log("steer.jsonl", {"t": int(t), "body": int(i), "step": s["id"], "ask": s["ask"], "did": s["plan"], "target": s["target"], "est": [round(float(v), 1) for v in e],
                                         "conf": round(float(mass[j]), 4), "goal": None, "on": False})
                continue
            if self.skey[i] != s["id"]:
                self.skey[i], self.shave[i], self.sjump[i] = s["id"], False, False
            if mass[j] < thr:
                self.sjump[i] = False
                self.counts["steer_low"] += 1
            elif not self.shave[i]:
                self.sg[i], self.shave[i] = e, True
            elif np.linalg.norm(e - self.sg[i]) <= point.JUMP:
                self.sg[i], self.sjump[i] = point.EMA * e + (1 - point.EMA) * self.sg[i], False
            elif self.sjump[i] and np.linalg.norm(e - self.scand[i]) <= point.JUMP:
                self.sg[i], self.sjump[i] = e, False
                self.counts["steer_jump_taken"] += 1
            else:
                self.scand[i], self.sjump[i] = e, True
                self.counts["steer_jump_held"] += 1
            self.son[i] = mass[j] >= thr
            if (t - i) % PLOG == 0:
                self.log("steer.jsonl", {"t": int(t), "body": int(i), "step": s["id"], "ask": s["ask"], "did": s["plan"], "target": s["target"], "est": [round(float(v), 1) for v in e],
                                         "conf": round(float(mass[j]), 4), "goal": [round(float(v), 1) for v in self.sg[i]], "on": bool(self.son[i])})
        self.counts["steer_ticks"] += int(self.son.sum())

    @torch.no_grad()
    def replan(self, t, prev, new):
        rp = [i for i in range(self.n) if self.closed[i] and self.son[i] and self.rp <= t - self.buf_t[i] < EVERY and (t - i) % EVERY != 0]
        if not rp:
            return
        for i in rp:
            b, e = self.plan.best[i], int(t - self.buf_t[i])
            self.plan.best[i] = None if b is None else torch.cat([b[e - 1:], b[-1:].expand(e - 1, -1)])
        self.plan(self.dyn, rp, self.tok3[rp], prev[rp], self.foot3[rp], torch.as_tensor(self.sg[rp], device=self.dev))
        best = torch.stack([self.plan.best[i] for i in rp]).cpu().numpy()
        p = torch.cat([onehot(prev[rp, 0], self.dyn.factors), onehot(prev[rp, 1], self.dyn.factors)], -1)
        h0 = self.dyn.init(self.tok3[rp], p, self.foot3[rp]) if self.motor is not None else None
        if self.motor is not None and self.motor.enabled and self.motor.sensor_validated:
            candidates = self.chunks.gseq(len(rp), K, self.dev)
            candidates[:, 0] = torch.as_tensor(best, device=self.dev)
            error = (torch.as_tensor(self.sg[rp], device=self.dev) - self.foot3[rp, -1, :2]) / 100
            chosen = torch.empty(len(rp), device=self.dev, dtype=torch.long)
            for j, i in enumerate(rp):
                length = min(self.rp, EVERY - (t - i) % EVERY)
                chosen[j] = self.motor.scores(self.dyn, h0[j:j + 1], candidates[j:j + 1], error[j:j + 1], length).argmax(1)[0]
            best = candidates[torch.arange(len(rp), device=self.dev), chosen].cpu().numpy()
        for j, i in enumerate(rp):
            self.buf[i], self.buf_t[i], new[i] = best[j], t, best[j, 0]
            if h0 is not None:
                self.motor_begin(i, t, h0[j].cpu().numpy(), prev[i, 1].cpu().numpy(), best[j])
            self.log("steered.jsonl", {"kind": "replan", "t": int(t), "body": int(i), "goal": [round(float(v), 1) for v in self.sg[i]], "pads": best[j, :self.rp].tolist()})
        self.counts["replans"] += len(rp)

    def label(self, t):
        for d in self.open:
            i, el = d["body"], t - d["t"]
            if el in (10, 20):
                a, b = d["t"] % RING, t % RING
                span = (np.arange(d["t"] + 1, t + 1)) % RING
                c = 0 if el == 10 else 2
                bad = self.r_dark[span, i].any() or self.r_cut[span, i].any() or d["reset"] > d["t"] or self.reset_at[i] > d["t"]
                if not bad:
                    d["cons"][c:c + 2] = (self.r_foot[b, i] - self.r_foot[a, i]) / 100.0
                air = self.r_air[span, i]
                k = 4 if el == 10 else 5
                d["cons"][k] = float(air.any())
                d["cons"][k + 2] = float((self.r_air[np.r_[a, span], i][:-1] & ~air).any())
                d["cons"][k + 4] = float(self.r_dark[span, i].any())
                if el == 20:
                    d["exe"] = self.ph[np.arange(d["t"] + 1, d["t"] + 21) % PH, i].astype(np.int8)
                    if not self.r_dark[span, i].any():
                        d["cons"][10] = 0.0
                    before, after = self.r_hud[(np.arange(d["t"] - 2, d["t"] + 1)) % RING, i], self.r_hud[(np.arange(t - 2, t + 1)) % RING, i]
                    if (before[:, 0] >= 0).all() and (after[:, 0] >= 0).all():
                        dc, ds = np.median(after[:, 2]) - np.median(before[:, 2]), np.median(after[:, 3]) - np.median(before[:, 3])
                        d["cons"][11], d["cons"][12] = float(1 <= dc <= 20), float(ds == 1)
            if el in HORIZONS and self.reset_at[i] <= d["t"]:
                h = HORIZONS.index(el)
                d["goals"][h], d["gmask"][h] = self.r_goal[t % RING, i], True
        while self.open and t - self.open[0]["t"] >= MATURE:
            self.mature(self.open.popleft(), t)

    def mature(self, d, t):
        rec = np.zeros((), self.DEC)
        for k in self.DEC.names:
            rec[k] = d[k]
        if self.dir is not None:
            self.disk.submit(two.append, self.dir / "decisions.bin", rec.tobytes())
        self.counts["matured"] += 1
        self.counts["labelled"] += int(d["y"] >= 0)
        if self.learn and self.ndata < len(self.data):
            with self.block:
                self.data[self.ndata] = rec
                self.ndata += 1

    def running(self, i, t):
        s = self.step[i]
        if s is None:
            return None
        return f"step {s['k'] + 1} '{s['do']}' running for {round((t - s['start']) / 10)} s of {s['within']}"

    def ask(self, t):
        th = self.th
        for i in np.argsort(th.asked, kind="stable"):
            if th.fut[i] is not None or self.held[i] is not None or t - th.asked[i] < GAP or t < 15 * i or self.dark[i] or self.sense.open[i] or self.sense.run0[i] >= 0:
                continue
            own = (None, "unread", "arrival") if self.goal_control is not None else (None, "unread")
            fresh = [s for s in self.ended[i] if t - s["end"] <= (MATURE if self.goal_control is not None else 150) and s.get("grade") is None and s.get("own") in own and not s.get("final")]
            if self.goal_control is not None:
                fresh = self.goal_control.offered(fresh)
            self.ended[i] = fresh
            if self.queue[i] and not fresh:
                continue
            slots = [self.slot(i, t - b) for b in BACK]
            if any(s is None for s in slots):
                continue
            if not th.free():
                return
            fr = torch.stack([self.rf[s, i] for s in slots] + [self.frames[i]]).cpu().numpy()
            if not th.ask(i, t, list(fr), self.running(i, t), fresh[:3]):
                return
            self.asktok[i] = (int(t), self.tok3[i, 2].clone())
            self.ended[i] = fresh[3:]
            self.asks.seed(i)
            self.log("asks.jsonl", {"body": int(i), "t": int(t), "ticks": [int(self.rt[s, i]) for s in slots] + [int(t)], "grade": [s["id"] for s in fresh[:3]]})

    def integrity(self):
        nets = {name: getattr(self, name).state_dict() for name in ("dyn", "foot", "flow", "ctrl") if isinstance(getattr(self, name), nn.Module)}
        return state_hash({"nets": nets, "point": self.pt.state() if self.pt is not None else None,
                           "goals": self.goal_control.state() if self.goal_control is not None else None,
                           "replay": self.data[:self.ndata], "w": self.w, "pw": self.pw})

    def start(self):
        if self.th is not None:
            self.th.start()
        if self.learn and self.thread is None:
            self.thread = threading.Thread(target=self.loop, daemon=True)
            self.thread.start()

    def loop(self):
        last = 0.0
        while not self.halt or self.saves:
            while self.saves:
                path, full, done = self.saves.popleft()
                try:
                    self.checkpoint(path, full)
                    done.set_result(path)
                except BaseException as e:
                    done.set_exception(e)
                    self.halt, self.save_error = True, e
                    if self.dir is not None:
                        (self.dir.parent / "STOP").touch()
                    raise
            if self.halt:
                break
            if self.yoke and time.time() - last > 5.0:
                last = time.time()
                for path, k in ((Path(self.yoke), "w"), (Path(self.yoke).with_name("point_gate.json"), "pw")):
                    try:
                        g = json.loads(path.read_text())
                    except (OSError, ValueError):
                        continue
                    setattr(self, k, 1.0 if g.get("open") else 0.0)
                    if k == "pw" and self.pt is not None:
                        self.pt.yoke(g.get("coverage"))
            try:
                if self.goal_control is not None:
                    self.goal_control.selector.update()
                    time.sleep(0.2)
                    continue
                if self.t >= self.next_check and self.motor is None and self.consequence is None:
                    self.next_check += CHECK
                    self.check()
                if self.pt is not None and self.t >= self.next_pcheck and self.consequence is None:
                    self.next_pcheck += PCHECK
                    self.pcheck()
                busy = self.update()
                if self.pt is not None and self.consequence is None:
                    busy = self.pt.train(int(self.t)) or busy
            except Exception as e:
                self.log("learn.jsonl", {"kind": "crash", "t": int(self.t), "error": repr(e)[:500]})
                if self.dir is not None:
                    (self.dir.parent / "STOP").touch()
                raise
            time.sleep(0.002 if busy else 0.2)

    def pool(self, mask):
        with self.block:
            n = self.ndata
            v = self.data[:n]
            ok = np.flatnonzero(mask(v) & ~v["held"])
        return v, ok

    def batch(self, v, ok):
        return v[ok[self.replay_rng.integers(0, len(ok), BATCH)]] if len(ok) else None

    def shuffled(self, v, ok, field, size):
        recent = ok[v["t"][ok] >= self.t - MEMORY]
        src = recent if len(recent) else ok
        return v[field][src[self.replay_rng.integers(0, len(src), size)]]

    def room(self, name, size):
        if size == 0 or self.used[name] + BATCH > RATIO * size:
            return False
        self.used[name] += BATCH
        return True

    def update(self):
        if self.consequence is not None:
            return self.consequence.update()
        if self.motor is not None:
            return self.motor.update()
        with self.block:
            n = self.ndata
        if n < 4 * BATCH:
            return False
        dev, losses, total = self.tdev, {}, 0.0
        to = lambda x, dt=torch.float32: torch.as_tensor(np.array(x), device=dev).to(dt)
        v, ok = self.pool(lambda v: np.ones(len(v), bool))
        if self.room("C", len(ok)):
            b = self.batch(v, ok)
            h0, exe = to(b["h0"]), to(b["exe"], torch.long)
            with torch.no_grad():
                xe = consequence_features(self.tdyn, h0, exe[:, None])[:, 0]
            for net, lab in ((self.live, b["cons"] if not self.shuffle else self.shuffled(v, ok, "cons", BATCH)), (self.base, self.shuffled(v, ok, "cons", BATCH))):
                l = closs(net.consequences(xe), to(lab))
                losses["C" + ("" if net is self.live else "_base")] = float(l.detach())
                total = total + l
        v, ok = self.pool(lambda v: v["xp"] & v["gmask"].any(1))
        if self.room("R", len(ok)):
            b = self.batch(v, ok)
            h0, futs, pick = to(b["h0"]), to(b["futs"], torch.long), to(b["pick"], torch.long)
            with torch.no_grad():
                x = feat(self.tdyn, h0, futs)
            for net, (gs, gm) in ((self.live, (b["goals"], b["gmask"]) if not self.shuffle else (self.shuffled(v, ok, "goals", BATCH), self.shuffled(v, ok, "gmask", BATCH))),
                                  (self.base, (self.shuffled(v, ok, "goals", BATCH), self.shuffled(v, ok, "gmask", BATCH)))):
                hz = np.array([self.replay_rng.choice(np.flatnonzero(m)) for m in gm])
                g = to(gs[np.arange(BATCH), hz])
                l = F.cross_entropy(net.r(x, g, to(hz / (len(HORIZONS) - 1)), train=True), pick)
                losses["R" + ("" if net is self.live else "_base")] = float(l.detach())
                total = total + l
        v, ok = self.pool(lambda v: v["y"] >= 0)
        if self.words is not None and self.room("Q", len(ok)):
            b = self.batch(v, ok)
            h0, futs, pick = to(b["h0"]), to(b["futs"], torch.long), to(b["pick"], torch.long)
            c = self.words.vectors(b["c"].tolist()).to(dev)
            wn = ipw(b["eps"], b["prop"])
            wt, self.wt = to(wn), (b["pick"].astype(np.int64), wn)
            with torch.no_grad():
                x = feat(self.tdyn, h0, futs)
            for net, ys in ((self.live, b["y"] if not self.shuffle else self.shuffled(v, ok, "y", BATCH)), (self.base, self.shuffled(v, ok, "y", BATCH))):
                y = to(ys)
                vv = net.v(h0, c)
                a = net.q(x, c, train=True)
                adv = a.gather(1, pick[:, None])[:, 0] - a.mean(1)
                l = F.binary_cross_entropy_with_logits(vv, y) + (F.binary_cross_entropy_with_logits(vv.detach() + adv, y, reduction="none") * wt).sum() / wt.sum().clamp_min(1e-6)
                losses["Q" + ("" if net is self.live else "_base")] = float(l.detach())
                total = total + l
        v, ok = self.pool(lambda v: v["xp"] & (v["did"] >= 0))
        if self.words is not None and self.room("D", len(ok)):
            b = self.batch(v, ok)
            h0, futs, pick = to(b["h0"]), to(b["futs"], torch.long), to(b["pick"], torch.long)
            with torch.no_grad():
                x = feat(self.tdyn, h0, futs)
            for net, dids in ((self.live, b["did"] if not self.shuffle else self.shuffled(v, ok, "did", BATCH)), (self.base, self.shuffled(v, ok, "did", BATCH))):
                c = self.words.vectors(dids.tolist()).to(dev)
                l = F.cross_entropy(net.q(x, c, train=True), pick)
                losses["D" + ("" if net is self.live else "_base")] = float(l.detach())
                total = total + l
        if not losses:
            return False
        self.opt.zero_grad()
        total.backward()
        self.opt.step()
        self.steps += 1
        for k, x in losses.items():
            self.loss[k] = 0.99 * self.loss.get(k, x) + 0.01 * x
        if self.steps % 50 == 0 or self.steps in (1, 10):
            with self.hlock:
                self.ctrl.load_state_dict({k: x.to(self.dev) for k, x in self.live.state_dict().items()})
            self.probe()
        return True

    @torch.no_grad()
    def heldout(self, net, v):
        dev, out = self.tdev, {}
        to = lambda x, dt=torch.float32: torch.as_tensor(np.array(x), device=dev).to(dt)
        tr, ho = v[~v["held"]], v[v["held"]][-6000:]
        if len(ho) == 0 or len(tr) == 0:
            return out
        mu, L, Z = np.nanmean(tr["cons"], 0), 0.0, 0.0
        for b in (ho[s:s + 256] for s in range(0, len(ho), 256)):
            y = to(b["cons"])
            L += float(closs(net.consequences(consequence_features(self.tdyn, to(b["h0"]), to(b["exe"], torch.long)[:, None])[:, 0]), y)) * len(b)
            Z += float(closs(const(mu, len(b), dev), y)) * len(b)
        out["C"] = (L / len(ho), Z / len(ho))
        r = ho[ho["xp"] & ho["gmask"][:, 1]]
        if len(r):
            L = sum(float(F.cross_entropy(net.r(feat(self.tdyn, to(b["h0"]), to(b["futs"], torch.long)), to(b["goals"][:, 1]), torch.full((len(b),), 0.25, device=dev)), to(b["pick"], torch.long), reduction="sum"))
                    for b in (r[s:s + 256] for s in range(0, len(r), 256)))
            out["R"] = (L / len(r), math.log(K))
        if self.words is not None and len(self.words.texts):
            d = ho[ho["xp"] & (ho["did"] >= 0)]
            if len(d):
                L = sum(float(F.cross_entropy(net.q(feat(self.tdyn, to(b["h0"]), to(b["futs"], torch.long)), self.words.vectors(b["did"].tolist()).to(dev)), to(b["pick"], torch.long), reduction="sum"))
                        for b in (d[s:s + 256] for s in range(0, len(d), 256)))
                out["D"] = (L / len(d), math.log(K))
            q, qt = ho[ho["y"] >= 0], tr[tr["y"] >= 0]
            if len(q) and len(qt):
                p, L = float(np.clip(qt["y"].mean(), 1e-3, 1 - 1e-3)), 0.0
                for b in (q[s:s + 256] for s in range(0, len(q), 256)):
                    h0, c, pick = to(b["h0"]), self.words.vectors(b["c"].tolist()).to(dev), to(b["pick"], torch.long)
                    a = net.q(feat(self.tdyn, h0, to(b["futs"], torch.long)), c)
                    L += float(F.binary_cross_entropy_with_logits(net.v(h0, c) + a.gather(1, pick[:, None])[:, 0] - a.mean(1), to(b["y"]), reduction="sum"))
                yq = q["y"].astype(np.float64)
                out["Q"] = (L / len(q), float(-(yq * math.log(p) + (1 - yq) * math.log(1 - p)).mean()))
        return out

    @torch.no_grad()
    def scores(self, net, rows):
        dev = self.tdev
        to = lambda x, dt=torch.float32: torch.as_tensor(np.array(x), device=dev).to(dt)
        out = {"q": [], "air": [], "r": []}
        for s in range(0, len(rows), 128):
            b = rows[s:s + 128]
            h0, futs = to(b["h0"]), to(b["futs"], torch.long)
            x = feat(self.tdyn, h0, futs)
            c = self.words.vectors(np.maximum(b["c"], 0).tolist()).to(dev) if self.words is not None and len(self.words.texts) else torch.zeros(len(b), NC, device=dev)
            out["q"].append(net.q(x, c).cpu().numpy())
            out["air"].append(net.consequences(consequence_features(self.tdyn, h0, futs))[..., CONS.index("air10")].cpu().numpy())
            out["r"].append(net.r(x, to(b["goals"][:, 1]), torch.full((len(b),), 0.25, device=dev)).cpu().numpy())
        return {k: np.concatenate(v) if v else np.zeros((0, K)) for k, v in out.items()}

    def check(self):
        with self.block:
            n = self.ndata
        v = self.data[:n]
        ev = v[v["held"] & v["xp"]]
        res = {"kind": "check", "t": int(self.t), "body_hours": round(self.t * self.n / 36000, 3), "steps": self.steps, "decisions": int(len(v)), "held_xp": int(len(ev))}
        heads, rq = {}, {}
        with self.hlock:
            heads["ctrl"], heads["base"] = copy.deepcopy(self.live).eval(), copy.deepcopy(self.base).eval()
        for name, net in heads.items():
            sc = self.scores(net, ev) if len(ev) else None
            if sc is None:
                continue
            pick = torch.as_tensor(ev["pick"].astype(np.int64))
            r = rq[name] = ranks(torch.as_tensor(sc["q"]), pick).numpy()
            lab = (ev["y"] >= 0) & (ev["y"] != 0.5) & (ev["c"] >= 0)
            res[f"q_auc_{name}"] = auc(-r[lab], ev["y"][lab] == 1.0)
            al = ~np.isnan(ev["cons"][:, CONS.index("air10")])
            ra = ranks(torch.as_tensor(sc["air"]), pick).numpy()
            res[f"c_auc_{name}"] = auc(-ra[al], ev["cons"][al, CONS.index("air10")] == 1.0)
            gm = ev["gmask"][:, 1]
            rr = ranks(torch.as_tensor(sc["r"]), pick).numpy()
            res[f"r_auc_{name}"] = float(1 - rr[gm].mean() / (K - 1)) if gm.any() else None
            res["q_n"], res["q_pos"], res["q_neg"] = int(lab.sum()), int((ev["y"][lab] == 1.0).sum()), int((ev["y"][lab] == 0.0).sum())
        for name, net in heads.items():
            for h, (lo, ch) in self.heldout(net, v).items():
                res.setdefault("heldout", {}).setdefault(h, {"chance": round(ch, 4)})[name] = round(lo, 4)
        for h, row in res.get("heldout", {}).items():
            self.above[h] = self.above[h] + 1 if row.get("ctrl", 0.0) > row["chance"] + SLACK else 0
        res["above_chance"], res["broken"] = [h for h in self.above if self.above[h] > 0], [h for h in self.above if self.above[h] >= 2]
        qa, qb = res.get("q_auc_ctrl"), res.get("q_auc_base")
        res["q_gain_p5"] = self.boot(ev, rq) if qa is not None and qb is not None else None
        res["gate"] = bool(qa is not None and qb is not None and res["q_n"] >= 30 and res["q_pos"] >= 5 and res["q_neg"] >= 5 and qa - qb >= BAR and res["q_gain_p5"] is not None and res["q_gain_p5"] > 0)
        if not self.yoke:
            self.w = 1.0 if res["gate"] else 0.0
            if self.dir is not None:
                tmp = self.dir / "gate.tmp"
                tmp.write_text(json.dumps({"open": res["gate"], "t": int(self.t), "time": time.time(), "check": len(self.gates)}))
                os.replace(tmp, self.dir / "gate.json")
        res["w"], res["loss"] = self.w, {k: round(x, 5) for k, x in self.loss.items()}
        self.gates.append(res)
        self.log("learn.jsonl", res)
        if self.dir is not None:
            self.save(self.dir / f"ckpt_{len(self.gates):02d}.pt", full=False)

    def pcheck(self):
        res = self.pt.check(int(self.t))
        if not self.yoke:
            self.pw = 1.0 if self.pt.open else 0.0
            if self.dir is not None:
                tmp = self.dir / "point_gate.tmp"
                tmp.write_text(json.dumps({"open": self.pt.open, "coverage": res.get("coverage_at_thr", 0.0), "thr": res.get("thr"), "t": int(self.t), "time": time.time(), "check": len(self.pt.checks)}))
                os.replace(tmp, self.dir / "point_gate.json")
        self.log("learn.jsonl", res | {"pw": self.pw})

    def boot(self, ev, rq, B=500):
        lab = (ev["y"] >= 0) & (ev["y"] != 0.5) & (ev["c"] >= 0)
        if lab.sum() < 10:
            return None
        st, y, ra, rb = ev["step"][lab], ev["y"][lab] == 1.0, rq["ctrl"][lab], rq["base"][lab]
        ids = np.unique(st)
        at = [np.flatnonzero(st == k) for k in ids]
        rng, out = np.random.default_rng(0), []
        for _ in range(B):
            j = np.concatenate([at[k] for k in rng.integers(0, len(ids), len(ids))])
            a, b = auc(-ra[j], y[j]), auc(-rb[j], y[j])
            if a is not None and b is not None:
                out.append(a - b)
        return round(float(np.percentile(out, 5)), 4) if len(out) >= 50 else None

    @torch.no_grad()
    def probe(self):
        with self.block:
            v = self.data[:self.ndata]
            ev = v[v["held"] & v["xp"] & (v["c"] >= 0)][:8].copy()
        row = {"kind": "update", "steps": self.steps, "loss": {k: round(x, 5) for k, x in self.loss.items()}, "data": int(self.ndata), "w": self.w}
        if len(ev) and self.words is not None:
            with self.hlock:
                net = copy.deepcopy(self.live).eval()
            sc = self.scores(net, ev)
            row["probes"] = [{"t": int(r["t"]), "body": int(r["body"]), "pick": int(r["pick"]), "y": float(r["y"]), "rank_pick": int((sc["q"][m] > sc["q"][m, r["pick"]]).sum()), "best": int(sc["q"][m].argmax()),
                              "spread": round(float(sc["q"][m].max() - sc["q"][m].min()), 5)} for m, r in enumerate(ev)]
        self.log("learn.jsonl", row)

    def save(self, path, full=True):
        if not self.learn:
            return
        done = Future()
        if self.thread is not None and self.thread.is_alive() and threading.current_thread() is not self.thread:
            self.saves.append((Path(path), full, done))
            return done
        self.checkpoint(Path(path), full)
        done.set_result(Path(path))
        return done

    def checkpoint(self, path, full=True):
        if self.th is not None and not self.th.read:
            self.th.flush()
            self.th.skills.save()
        with self.lock:
            clock = {k: cpu_state(getattr(self, k)) for k in ("t", "sid", "deaths", "alive")}
            control = {"rng": self.rng.bit_generator.state, "chunks_rng": self.chunks.rng.bit_generator.state, "chunks_cur": self.chunks.cur.copy(),
                       "chunks_pos": self.chunks.pos, "chunks_gen": {str(k): g.get_state().cpu() for k, g in self.chunks.gen.items()},
                       "plan_rng": self.plan.rng.bit_generator.state}
            thinker = None if self.th is None else {"did": self.th.did, "cap": self.th.cap, "notebook": str(self.th.book.root.resolve())}
            censored = len(self.open)
            with self.block:
                n = self.ndata
            if full and self.pt is not None:
                inbox, self.pt.inbox = self.pt.inbox, collections.deque()
        word_state = self.words.state() if self.words is not None else None
        sd = {"heads": cpu_state(self.live.state_dict()), "base": cpu_state(self.base.state_dict()), "ctrl": cpu_state(self.ctrl.state_dict()),
              "w": self.w, "learner": "body", "t": clock["t"], "steps": self.steps, "gates": copy.deepcopy(self.gates), "shuffle": self.shuffle,
              "meta": copy.deepcopy(self.meta), "words": word_state["texts"] if word_state is not None else [], "point": self.pt.state() if self.pt is not None else None, "pw": self.pw}
        if self.thinker_provider is not None:
            sd["thinker_provider"] = copy.deepcopy(self.thinker_provider)
        if self.goal_control is not None:
            sd["goal_control"] = self.goal_control.state()
        if self.motor is not None:
            sd["motor"] = cpu_state(self.motor.state(full))
        if self.consequence is not None:
            sd["consequence"] = cpu_state(self.consequence.state())
        if sd["point"] is not None:
            sd["point"]["net"] = cpu_state(self.pt.net.state_dict())
        if full:
            if self.pt is not None:
                self.pt.drain(inbox)
            point_state = self.pt.resume_state(drain=False) if self.pt is not None else None
            sd["resume"] = {"version": 1, "config": self.config, "run": str(self.dir.parent.resolve()) if self.dir is not None else None, "clock": clock,
                            "control": control, "thinker": thinker, "boundary_censored": censored, "opt": cpu_state(self.opt.state_dict()), "data": self.data[:n].copy(),
                            "words": word_state, "point": cpu_state(point_state),
                            "training": {k: cpu_state(getattr(self, k)) for k in ("used", "above", "loss", "next_check", "next_pcheck", "curves")},
                            "rng": {"replay": self.replay_rng.bit_generator.state, "cpu": torch.get_rng_state(),
                                    "cuda": {str(d): torch.cuda.get_rng_state(d).cpu() for d in {self.dev, self.tdev} if d.type == "cuda"}}}
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        with tmp.open("wb") as fh:
            torch.save(sd, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)

    def restore(self, sd):
        try:
            r = sd["resume"]
            if r["version"] != 1 or r["config"] != self.config:
                raise ValueError("incompatible body continuation configuration")
            if r["run"] != (str(self.dir.parent.resolve()) if self.dir is not None else None):
                raise ValueError("resume in the original run directory to retain the notebook, evidence and ordinary game saves")
            data = r["data"]
            if data.dtype != self.DEC or len(data) > len(self.data):
                raise ValueError("incompatible body replay")
            if self.words is not None:
                if r["words"]["texts"] != sd["words"]:
                    raise ValueError("body replay word order changed")
                self.words.restore(r["words"])
            nc = len(self.words.texts) if self.words is not None else 0
            if len(data) and any((data[k] < -1).any() or (data[k] >= nc).any() for k in ("c", "did")):
                raise ValueError("invalid body replay word references")
            self.live.load_state_dict(sd["heads"])
            self.base.load_state_dict(sd["base"])
            self.ctrl.load_state_dict(sd["ctrl"])
            self.opt.load_state_dict(r["opt"])
            if sd["steps"] and not r["opt"]["state"]:
                raise ValueError("body optimizer state is missing after training")
            self.ndata = len(data)
            self.data[:self.ndata] = data
            for k in ("used", "above", "loss", "next_check", "next_pcheck", "curves"):
                v = r["training"][k]
                setattr(self, k, collections.Counter(v) if k in ("used", "above") else copy.deepcopy(v))
            for k in ("t", "sid", "deaths", "alive"):
                setattr(self, k, r["clock"][k])
            self.steps, self.gates, self.w, self.pw = sd["steps"], sd["gates"], sd["w"], sd["pw"]
            c = r["control"]
            self.rng.bit_generator.state = c["rng"]
            self.chunks.rng.bit_generator.state = c["chunks_rng"]
            self.chunks.cur, self.chunks.pos = c["chunks_cur"].copy(), c["chunks_pos"]
            self.chunks.gen = {torch.device(k): torch.Generator(k).set_state(v) for k, v in c["chunks_gen"].items()}
            self.plan.rng.bit_generator.state = c["plan_rng"]
            if self.pt is not None:
                self.pt.restore(r["point"])
            if self.th is not None:
                self.th.did = r["thinker"]["did"]
            if self.dir is not None and (self.dir.parent / "trace.bin").exists():
                from couch.agent.play import TRACE
                trace = self.dir.parent / "trace.bin"
                count = trace.stat().st_size // TRACE.itemsize
                if count:
                    with trace.open("rb") as fh:
                        fh.seek((count - 1) * TRACE.itemsize)
                        self.t = max(self.t, int(np.frombuffer(fh.read(TRACE.itemsize), TRACE)["tick"][0]) + 1)
                    self.sid = max(self.sid, self.n * (self.t + 1))
                    if self.th is not None:
                        self.th.did = max(self.th.did, self.n * (self.t + 1))
            self.cold = True
            self.resume_rng = r["rng"]
            self.restore_rng()
            if "motor" in sd:
                self.enable_motor(sd["motor"])
                self.restore_rng()
            if "consequence" in sd:
                self.enable_consequence(sd["consequence"])
                self.restore_rng()
            self.log("learn.jsonl", {"kind": "resume", "t": self.t, "steps": self.steps, "data": self.ndata, "boundary_censored": r["boundary_censored"]})
        except KeyError as e:
            raise ValueError(f"incomplete body continuation checkpoint: missing {e}") from e

    def restore_rng(self):
        if self.resume_rng is not None:
            self.replay_rng.bit_generator.state = self.resume_rng["replay"]
            torch.set_rng_state(self.resume_rng["cpu"])
            for dev, state in self.resume_rng["cuda"].items():
                torch.cuda.set_rng_state(state, dev)

    def prepare(self, tick0):
        self.t = max(self.t, int(tick0))
        self.restore_rng()
        self.resume_rng = None
        if not self.learn and self.dir is not None and self.frozen_hash is None:
            self.frozen_hash = self.integrity()
            self.log("frozen_state.jsonl", {"phase": "start", "sha256": self.frozen_hash})

    def stop(self):
        self.halt = True
        if self.thread is not None:
            self.thread.join()
        if self.save_error is not None:
            raise RuntimeError("body checkpoint failed") from self.save_error
        if self.th is not None:
            self.th.stop()
        for i in range(self.n):
            if self.step[i] is not None:
                self.end(i, self.t, "reset")
        if self.learn and self.ndata and self.consequence is None and self.goal_control is None:
            self.check()
        if self.learn and self.pt is not None and self.consequence is None and self.goal_control is None:
            self.pcheck()
        if self.dir is not None and self.learn:
            self.save(self.dir / "final.pt")
        changed = False
        if self.frozen_hash is not None:
            after = self.integrity()
            changed = after != self.frozen_hash
            self.log("frozen_state.jsonl", {"phase": "end", "sha256": after, "unchanged": not changed})
        self.disk.shutdown(wait=True)
        if changed:
            raise RuntimeError("frozen learned state changed during evaluation")

    def stats(self):
        c, self.counts = self.counts, collections.Counter()
        out = {"learner": "body", "decisions": c["decisions"], "experiments": c["experiments"], "decisions_step": c["decisions_step"], "matured": c["matured"], "labelled": c["labelled"],
               "updates": self.steps, "data": self.ndata, "w": self.w, "deaths_total": self.deaths, "alive_body_min": round(self.alive / 600, 2), "loss": {k: round(x, 5) for k, x in self.loss.items()},
               "ticks": c["ticks"], "pw": self.pw, "replay_capacity": len(self.data), "replay_full": bool(self.learn and self.ndata >= len(self.data))}
        if self.goal_control is not None:
            out |= {"goal_rows": len(self.goal_control.selector.rows), "goal_seen": self.goal_control.selector.seen, "goal_mode": self.goal_control.mode}
        if self.pt is not None:
            out |= {"point_steps": self.pt.steps, "point_thr": None if math.isinf(self.pt.thr) else round(self.pt.thr, 4), "point_open": self.pt.open, "point_dropped_full": self.pt.full}
        if self.motor is not None:
            out |= {"motor_updates": self.motor.steps, "motor_data": self.motor.size, "motor_enabled": self.motor.enabled,
                    "motor_sensor_validated": self.motor.sensor_validated, "motor_loss": self.motor.loss}
        if self.consequence is not None:
            out |= {"consequence_updates": self.consequence.learner.steps, "consequence_rows": len(self.consequence.learner.data),
                    "consequence_loss": self.consequence.learner.loss, "consequence_control": self.consequence.enabled,
                    "motion_rows": len(self.consequence.motion.data), "motion_seen": self.consequence.motion.model.seen,
                    "motion_control": self.consequence.motion.control is not None,
                    "motion_choices": c["motion_choices"], "motion_changed": c["motion_changed"]}
        out |= {k: v for k, v in c.items() if k.startswith(("end_", "answer_", "fade_", "graded_", "hint_", "cuts", "late_", "steps", "arrived", "steer_", "target_", "replans", "things"))}
        return out | (self.th.stats() if self.th is not None else {})


def frozen_manifest(model=MODEL):
    return {"play": two.digest(PLAY), "reflect": two.digest(player.REFLECT), "base": two.digest(player.BASE), "quiet": two.digest(QUIET), "schema": two.digest(schema()), "model": model,
            "effort": EFFORT, "cadence": two.digest(CADENCE)}


def load(path, n, factors, device="cuda", goals=None, samples=256, seed=0, learn=True, train_device=None, run=None, brief=None, shuffle=False, hw=(240, 320), buttons=(), camera=(), points=0.0,
         notebook=None, yoke=None, inflight=CALLS, steer_force=0, xp=None, replan=REPLAN, motor_credit=0, consequence=0, motion_control=0, motion_goals=None, goal_select="off", thinker_cap=None, thinker=None, thinker_model=None, local_url="http://127.0.0.1:8100/v1/chat/completions", local_model="qwen3.8-27b-fp8", **kw):
    xp = (EPS, EPS_FAIL) if xp is None else tuple(float(v) for v in xp)
    from couch.agent.words import Words
    dev = torch.device(device)
    sd, heads, w, pstate, pw = torch.load(path, map_location="cpu", weights_only=False), None, 0.0, None, 0.0
    saved = None
    if "heads" in sd:
        saved = sd
        if learn and "resume" not in sd:
            raise ValueError("this body checkpoint is inference-only: optimizer/replay state was not saved; use --frozen 1 or a full continuation checkpoint")
        if learn and (run is None or sd["resume"].get("run") != str(Path(run).resolve())):
            raise ValueError("resume in the original run directory to retain the notebook, evidence and ordinary game saves")
        heads, w, pstate, pw = Heads(), float(sd.get("w", 0.0)), sd.get("point"), float(sd.get("pw", 0.0))
        heads.load_state_dict(sd.get("ctrl", sd["heads"]))
        if pstate is not None and "net" in pstate:
            pstate = pstate | {"live": pstate["net"]}
        if sd.get("resume", {}).get("point") is not None:
            pstate = pstate | {"live": sd["resume"]["point"]["net"]}
        path = sd["meta"]["manifest"]["parent_path"]
        if learn and two.digest(Path(path).read_bytes()) != sd["meta"]["manifest"].get("parent"):
            raise ValueError("body continuation parent hash mismatch")
        sd = torch.load(path, map_location="cpu", weights_only=False)
    if learn and saved is None and run is not None and (Path(run) / "body" / "decisions.bin").exists():
        raise ValueError("existing body experience requires its full continuation checkpoint")
    if goals not in ("think", "reflex"):
        raise ValueError("couch.agent.body takes --goals think (the thinker on) or reflex (the f5_sol head only)")
    dyn, foot, flow, reflex = Dyn(factors).to(dev).eval(), Foot().to(dev).eval(), Flow(factors).to(dev).eval(), Head().to(dev).eval()
    dyn.load_state_dict(grow(dyn.state_dict(), sd["dyn"]), strict=False)
    foot.load_state_dict(sd["foot"])
    flow.load_state_dict(sd["flow"])
    reflex.load_state_dict(sd["reflex"])
    man = frozen_manifest() | {"brief": two.digest(brief or ""), "parent": two.digest(Path(path).read_bytes()), "parent_path": str(Path(path).resolve()), "calls_in_flight": int(inflight), "steer_force": bool(steer_force), "xp": list(xp), "replan": int(replan)}
    if learn and saved is not None:
        old = saved["meta"]["manifest"]
        if any(old.get(k) != v for k, v in man.items()):
            raise ValueError("body continuation manifest changed")
    previous_provider = saved.get("thinker_provider", {"provider": "codex", "model": MODEL}) if saved is not None else {"provider": "codex", "model": MODEL}
    if thinker is None:
        thinker = previous_provider["provider"]
        if thinker in ("local", "claude") and thinker_model is None:
            thinker_model = previous_provider["model"]
    active_model = thinker_model or (local_model if thinker == "local" else "haiku" if thinker == "claude" else MODEL)
    th = words = src = None
    if goals == "think":
        from couch.agent.s2 import S2
        words = Words(os.environ.get("BODY_WORDS_DEVICE", "cuda:2"))
        stored_thinker = saved.get("resume", {}).get("thinker") if saved is not None else None
        prior_thinker = stored_thinker if learn else None
        src = Path(notebook) if notebook else Path(stored_thinker["notebook"]) if stored_thinker else Path(path).parent / "notebook"
        dst = Path(run) / "notebook"
        if prior_thinker and (src.resolve() != dst.resolve() or not dst.is_dir() or (notebook and Path(notebook).resolve() != dst.resolve())):
            raise ValueError("continuation requires the existing notebook in the original run")
        if not dst.exists():
            shutil.copytree(src, dst)
        (Path(run) / "body").mkdir(parents=True, exist_ok=True)
        if thinker in ("local", "claude"):
            from couch.agent.s2 import Claude, Local
            client = Claude if thinker == "claude" else Local
            s2 = client(url=local_url, model=active_model, workers=int(inflight), timeout=WAIT,
                        log=str(Path(run) / "body" / (thinker + "_raw.jsonl")))
            cap = None
        else:
            s2 = S2(model=MODEL, effort=EFFORT, workers=n + 4, timeout=WAIT + 30, log=str(Path(run) / "body" / "s2_raw.jsonl"), max_weekly=99, base=player.BASE, instructions=QUIET, cool=COOL)
            if s2.weekly is None:
                s2.close()
                raise RuntimeError("the Codex weekly meter cannot be read")
            if not points or points <= 0:
                s2.close()
                raise ValueError("--points: the card's Codex points above the meter at launch")
            cap = prior_thinker["cap"] if prior_thinker else float(os.environ["BODY_CAP"]) if os.environ.get("BODY_CAP") else s2.weekly + points
            if thinker_cap is not None:
                previous_cap, cap = cap, min(float(thinker_cap), s2.weekly + points)
                player.jlog(Path(run) / "body" / "meter.jsonl", {"cap_amendment": cap, "previous_cap": previous_cap})
            if cap <= s2.weekly:
                s2.close()
                raise ValueError(f"the Codex meter {s2.weekly} is already at the cap {cap}")
            s2.max_weekly = cap
            player.jlog(Path(run) / "body" / "meter.jsonl", {"time": round(time.time(), 1), "weekly": s2.weekly, "start": True, "cap": cap, "points": points})
            active_model = MODEL
        th = Commands(s2, brief, n, player.Notebook(dst), run, words, hw, read=not learn, reflect=CADENCE["reflect_s"], effort=EFFORT, model=active_model, wait=WAIT, cap=cap, slots=Slots(int(inflight)), space=SPACE)
        player.jlog(Path(run) / "body" / "provider.jsonl", {"provider": thinker, "model": active_model, "cap": cap, "local_url": local_url if thinker == "local" else None})
        man["notebook"] = two.book_sha(src)
    print(json.dumps({"body_loaded": {str(path): man["parent"]}, "goals": goals, "learn": bool(learn), "shuffle": bool(shuffle), "yoke": yoke, "manifest": man,
                      "notebook": None if src is None else {"from": str(src), "sha": man.get("notebook")}}), flush=True)
    b = Body(dyn, foot, flow, Proposer(reflex, n), n, factors, dev, hw, samples, seed, th, words, heads, learn, shuffle, run, buttons, camera, train_device, yoke=yoke, meta={"manifest": man},
             pstate=pstate if words is not None else None, force=bool(steer_force), xp=xp, replan=replan)
    b.thinker_provider = {"provider": thinker, "model": active_model, "previous": {k: previous_provider[k] for k in ("provider", "model")}}
    if learn and saved is not None:
        try:
            b.restore(saved)
        except BaseException:
            if b.th is not None:
                b.th.stop()
            b.disk.shutdown(wait=True)
            raise
    if not learn:
        if words is not None and saved is not None and saved.get("resume", {}).get("words") is not None:
            words.restore(saved["resume"]["words"])
        b.eps, b.w = (0.0, 0.0), w
        b.pw = pw if b.pt is not None else 0.0
        if saved is not None and "motor" in saved:
            b.enable_motor(saved["motor"])
        if saved is not None and "consequence" in saved:
            b.enable_consequence(saved["consequence"])
    if motor_credit and b.motor is None:
        b.enable_motor()
    if consequence and b.consequence is None:
        b.enable_consequence()
    if motion_control > 0:
        if b.consequence is None:
            b.enable_consequence()
        bank = None if not motion_goals else np.load(motion_goals)["targets"]
        b.consequence.motion.enable(bank, seed=seed, learn=learn, report=b.log)
    if motion_control < 0 and b.consequence is not None:
        b.consequence.motion.control = None
    if goal_select != "off":
        if b.th is None or b.consequence is not None or b.motor is not None:
            raise ValueError("goal-choice instrument needs the thinker and unchanged pointer navigator")
        b.goal_control = goal_learning.Control(b, goal_select, seed, saved.get("goal_control") if saved is not None else None)
    elif saved is not None and "goal_control" in saved and learn:
        raise ValueError("continuing goal state requires an explicit --goal-select mode")
    return b
