import copy
import hashlib
import json
import threading
from pathlib import Path

import numpy as np
import torch
from PIL import Image


PROMPT = """Your plan is now a choice, not a sequence. Give 2-3 INDEPENDENT alternatives that can each be attempted immediately from the NOW image. Put your current best choice first. Each alternative must have its own visible target from things. Never propose a later dependent step as an alternative. The body will select ONE alternative and execute it with its existing controller. The hint applies only to alternative 1.

For each ended attempt, extra images follow the four navigation images: exact START, MIDDLE, END images, in that order. Grade only that attempt's numbered images, not the latest navigation image. worked describes completing the chosen subgoal. progress separately describes advancement toward the game's ultimate objective in the brief: forward, backward, unchanged, or unknown. An easy completed subgoal, a new camera view, moving around, or a plausible story does not itself establish advancement. Use unknown unless you can point to visible evidence in the paired images. evidence names the concrete visible difference and explains its relevance to the ultimate objective. objective_event is true only for a NEW visibly completed game objective between START and END, never merely approaching one or seeing an unchanged counter. When uncertain it is false. You do not see the selection scores or training arm. There is no payment for saying yes. These are your own observations of your own play; preserve uncertainty.
"""


def schema(base):
    result = copy.deepcopy(base)
    g = result["properties"]["grades"]["items"]
    g["properties"].update(progress={"type": "string", "enum": ["forward", "backward", "unchanged", "unknown"]},
                           evidence={"type": "string"}, objective_event={"type": "boolean"})
    g["required"] += ["progress", "evidence", "objective_event"]
    return result


def attach(parsed, raw):
    if parsed is None:
        return None
    for g in raw.get("grades", []):
        k = g.get("step")
        if k in parsed["grades"]:
            parsed["grades"][k].update(progress=g.get("progress", "unknown"), evidence=str(g.get("evidence", ""))[:500], objective_event=g.get("objective_event") is True)
    return parsed


class Selector:
    def __init__(self, seed=0, learn=True):
        self.learn = learn
        self.rng = np.random.default_rng(seed)
        rng = np.random.default_rng(71291)
        self.vproj = rng.normal(size=(64, 32)).astype(np.float64) / 8
        self.gproj = rng.normal(size=(256, 32)).astype(np.float64)
        self.a = np.eye(97, dtype=np.float64) * 2
        self.b = np.zeros((97, 2), np.float64)
        self.weights = np.zeros((97, 2), np.float64)
        self.rows, self.pending, self.batches = [], [], []
        self.ids, self.seen, self.lock = set(), 0, threading.RLock()

    def features(self, context, embeddings):
        c, g = np.asarray(context, np.float64), np.asarray(embeddings, np.float64)
        if c.shape != (64,) or g.ndim != 2 or g.shape[1] != 256 or not np.isfinite(c).all() or not np.isfinite(g).all():
            raise ValueError("goal features must be finite 64D context and Nx256D goals")
        c = np.tanh((c * (8 / max(1e-8, np.linalg.norm(c)))) @ self.vproj)
        g = np.tanh(g @ self.gproj)
        return np.concatenate([np.ones((len(g), 1)), np.broadcast_to(c, g.shape), g, g * c], 1)

    def choose(self, context, embeddings, mode="learn"):
        x = self.features(context, embeddings)
        if not len(x):
            raise ValueError("no alternative goals")
        with self.lock:
            scores = x @ self.weights[:, int(mode == "shuffled")]
            prior = np.zeros(len(x)); prior[0] = .1
            greedy = int((scores + prior).argmax()) if mode != "prior" else 0
            eps = .25 if self.learn and mode == "learn" else 0.
            pick = int(self.rng.integers(len(x))) if eps and self.rng.random() < eps else greedy
            prop = eps / len(x) + (1 - eps) * (pick == greedy)
            return {"pick": pick, "prop": float(prop), "scores": scores.tolist(), "seen": self.seen, "mode": mode}

    def add(self, row):
        if not self.learn:
            return False
        r = copy.deepcopy(row)
        x = self.features(r["context"], r["goals"])
        if not 0 <= r["pick"] < len(x) or not 0 < r["prop"] <= 1 or r["outcome"] not in (-1., 0., 1.):
            raise ValueError("invalid goal outcome")
        with self.lock:
            if r["id"] in self.ids:
                return False
            self.ids.add(r["id"])
            self.rows.append(r)
            self.pending.append(len(self.rows) - 1)
        return True

    def update(self, force=False):
        with self.lock:
            if not self.pending or not self.learn:
                return False
            if len(self.pending) < 16 and not force and not any(self.rows[k].get("objective_target") for k in self.pending):
                return False
            ids = self.pending[:32]
            self.pending = self.pending[len(ids):]
            rows = [self.rows[k] for k in ids]
            x = np.stack([self.features(r["context"], r["goals"])[r["pick"]] for r in rows])
            y = np.array([r["outcome"] for r in rows])
            order = self.rng.permutation(len(rows))
            self.a += x.T @ x
            self.b += x.T @ np.stack([y, y[order]], 1)
            self.weights = np.linalg.solve(self.a, self.b)
            self.seen += len(rows)
            self.batches.append({"ids": ids, "shuffle": order.tolist()})
            return True

    def state(self):
        with self.lock:
            return copy.deepcopy({k: getattr(self, k) for k in ("a", "b", "weights", "rows", "pending", "batches", "ids", "seen")} | {"rng": self.rng.bit_generator.state})

    def restore(self, state):
        with self.lock:
            for k in ("a", "b", "weights", "rows", "pending", "batches", "ids", "seen"):
                setattr(self, k, copy.deepcopy(state[k]))
            self.rng.bit_generator.state = copy.deepcopy(state["rng"])


class Control:
    def __init__(self, actor, mode, seed, saved=None):
        self.actor, self.mode = actor, mode
        self.selector = Selector(seed, actor.learn and mode == "learn")
        self.attempts, self.clips, self.waiting = {}, {}, {}
        self.root = actor.dir / "goal_clips"
        self.root.mkdir(exist_ok=True)
        self.signature = hashlib.sha256(PROMPT.encode()).hexdigest()
        if saved is not None:
            if saved["signature"] != self.signature:
                raise ValueError("goal prompt changed across continuation")
            self.selector.restore(saved["selector"])
        actor.th.goal_control = self
        actor.th.schema = schema(actor.th.schema)

    def use(self, i, t, t0, a):
        b = self.actor
        plans = a["plan"]
        if not plans:
            return a
        context = b.tok3[i, -1].float().mean((0, 1)).cpu().numpy()
        vectors = b.words.vectors([s["c"] for s in plans]).cpu().numpy()
        choice = self.selector.choose(context, vectors, self.mode)
        pick = choice["pick"]
        chosen = copy.deepcopy(plans[pick])
        self.waiting[i] = {"context": context, "goals": vectors, **choice, "choices": [s["do"] for s in plans], "asked": int(t0), "selected": int(t)}
        return a | {"plan": [chosen], "hint": a["hint"] if pick == 0 else None}

    def begin(self, i, t, s):
        if i not in self.waiting:
            return
        r = self.waiting.pop(i)
        if r is None:
            return
        r.update(id=int(s["id"]), body=int(i), start=int(t), first_possible_effective_tick=int(t + 1))
        self.attempts[s["id"]] = r
        self.clips[s["id"]] = [(int(t), self.actor.frames[i].cpu().numpy().copy())]
        self.actor.log("goal_choices.jsonl", {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in r.items()})

    def frame(self, t):
        for i, s in enumerate(self.actor.step):
            if s is not None and s["id"] in self.clips and t % 10 == 0:
                self.clips[s["id"]].append((int(t), self.actor.frames[i].cpu().numpy().copy()))

    def end(self, i, t, s, why):
        sid = s["id"]
        if sid not in self.attempts:
            return
        r = self.attempts[sid]
        r.update(end=int(t), why=why, censored=why in ("reset", "faded", "died"))
        frames = [(tick, fr) for tick, fr in self.clips[sid] if tick <= t]
        if why != "faded":
            frames.append((int(t), self.actor.frames[i].cpu().numpy().copy()))
        chosen = [frames[0], frames[len(frames) // 2], frames[-1]]
        self.clips[sid] = chosen
        paths = []
        for j, (tick, frame) in enumerate(chosen):
            path = self.root / f"{sid}_{j}_{tick}.png"
            self.actor.disk.submit(Image.fromarray(frame).save, path)
            paths.append(str(path.resolve()))
        r.update(frame_ticks=[q[0] for q in chosen], paths=paths)
        if r["censored"]:
            self.actor.log("goal_outcomes.jsonl", {"id": sid, "body": i, "end": t, "censored": why, "outcome": None})

    def offered(self, steps):
        return [s for s in steps if s["id"] in self.clips and
                (not self.attempts[s["id"]].get("censored", True) or
                 self.attempts[s["id"]].get("why") == "faded" and s.get("own") == "arrival")]

    def images(self, steps):
        return [frame for s in steps for _, frame in self.clips[s["id"]]]

    def settle(self, s):
        sid, g = s["id"], s.get("grade")
        r = self.attempts.get(sid)
        if r is None or r.get("settled") or g is None:
            return
        r["settled"] = True
        progress = g.get("progress", "unknown")
        event = g.get("objective_event") is True
        frames = self.clips.get(sid, [])
        changed = bool(frames) and any(not np.array_equal(frames[0][1], frame) for _, frame in frames[1:])
        eligible = event and progress in ("forward", "unknown") and changed and bool(g.get("evidence", "").strip())
        boundary_event = eligible and r.get("why") == "faded" and s.get("own") == "arrival"
        y = {"forward": 1., "backward": -1., "unchanged": 0.}.get(progress)
        if event:
            y = 1. if eligible else None
        if r.get("censored") and not boundary_event or len(set(r["choices"])) < 2 and not eligible or not g.get("evidence", "").strip() or s.get("own") == "died":
            y = None
        r.update(outcome=y, progress=progress, evidence=g.get("evidence", ""), worked=g["worked"], objective_event=event,
                 objective_target=event and y == 1., boundary_event=boundary_event and y == 1., reward_rule="objective-or-progress-v2")
        if y is not None:
            self.selector.add(r)
        self.actor.log("goal_outcomes.jsonl", {k: v for k, v in r.items() if k not in ("context", "goals", "scores")})
        self.clips.pop(sid, None)

    def state(self):
        return {"signature": self.signature, "selector": self.selector.state(), "mode": self.mode}
