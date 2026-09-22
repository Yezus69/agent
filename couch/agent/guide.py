import base64
import io
import json
import os
import re
import time
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image

from couch.configs import load as load_config

URL = os.environ.get("COUCH_THINK_URL", "http://127.0.0.1:8091")

CORE = """You are System 2, the thinker of one game-playing agent. System 1 plays every 100 ms and never waits for you.
In each scene System 1 steers the avatar toward the target object you named for that scene: a small vision model
reads, on every frame, where that object is (left/middle/right/none) and how close the avatar is to it
(near/far/unknown), and System 1's learned map of how the stick moves things on screen chooses the pad.
Your job is to name what System 1 should move toward next. You never press buttons and you never judge success:
progress is measured from the agent's own play (which scenes it reaches and how long it stays).
A good target is VISIBLE in the frames you are shown, lies on the way to the next step of the objective, and is
named as it looks on screen (a short noun phrase with colour and shape) so that it can be recognised in single
frames. If a previous target did not help, say why and name a different one."""

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["seen", "reason", "name", "phrase", "use"], "properties": {
    "seen": {"type": "string"}, "reason": {"type": "string"},
    "name": {"type": "string", "pattern": "^[a-z][a-z0-9_]{1,23}$"}, "phrase": {"type": "string"},
    "use": {"type": "string", "enum": ["replace", "add"]}}}


def episodes(run, last=200):
    out = []
    for p in sorted((Path(run) / "episodes").glob("e*_*.npz"), key=lambda p: p.stat().st_mtime)[-last:]:
        z = np.load(p)
        out.append((p, list(z["scene"]), json.loads(str(z["outcome"])), list(z["target"])))
    return out


def ledger(run, plan, last=200):
    order = [s["name"] for s in reversed(plan["scenes"])]
    rank = {s: i for i, s in enumerate(order)}
    rows = {s: {"entered": 0, "exited": 0, "ended": 0, "decisions": 0} for s in order}
    for _, scenes, outcome, _ in episodes(run, last):
        seen = [s for s in scenes if s in rank]
        if not seen or outcome.get("censored"):
            continue
        top = max(rank[s] for s in seen)
        for s in set(seen):
            rows[s]["entered"] += 1
            rows[s]["exited"] += int(top > rank[s])
            rows[s]["decisions"] += sum(x == s for x in seen)
        rows[order[top]]["ended"] += 1
    return {s: r | {"exit_rate": round(r["exited"] / r["entered"], 3) if r["entered"] else None, "mean_seconds": round(r["decisions"] / r["entered"], 1) if r["entered"] else None} for s, r in rows.items()}


def frontier(led, least=3):
    reached = [s for s, r in led.items() if r["entered"] >= least]
    return reached[-1] if reached else None


def trials(run, scene, target, last=200, least=20):
    return [(p, [i for i, (s, t) in enumerate(zip(scenes, targets)) if s == scene and t == target]) for p, scenes, _, targets in episodes(run, last)
            if sum(s == scene and t == target for s, t in zip(scenes, targets)) >= least]


def stall_frames(run, scene, target, k=12, seed=0):
    rng, picks = np.random.default_rng(seed), []
    for p, idx in trials(run, scene, target):
        if len(idx) >= 20:
            picks.append((p, idx[len(idx) // 3:]))
    rng.shuffle(picks)
    out = []
    for p, idx in picks[:k]:
        z = np.load(p)
        i = idx[int(rng.integers(len(idx)))]
        out.append(bytes(z["jpg"][z["off"][i]:z["off"][i + 1]]))
    return out


class Guide:
    def __init__(self, run, game, labeler=None):
        self.run, self.body = Path(run), Path(run) / "mind" / "body"
        self.brief = load_config(game)["brief"]
        self.notes = self.run / "mind" / "guide.jsonl"
        self.labeler = labeler

    def plan(self):
        return json.loads((self.body / "plan.json").read_text())

    def history(self):
        return [json.loads(l) for l in self.notes.read_text().splitlines()] if self.notes.exists() else []

    def note(self, row):
        with open(self.notes, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row | {"wall": time.time()}) + "\n")

    def ask(self, scene, jpegs, led):
        plan = self.plan()
        nouns = next(s for s in plan["scenes"] if s["name"] == scene).get("nouns", [])
        texts = {n: self.noun_text(n) for n in nouns}
        past = [h for h in self.history() if h.get("scene") == scene][-6:]
        text = (f"SCENE '{scene}' is the deepest scene the agent reaches regularly, and it rarely gets further.\n"
                f"Ledger of the agent's own recent episodes (no telemetry): {json.dumps(led)}\n"
                f"Current targets for this scene, in order (the first is always pursued, later ones take over while visible): {json.dumps(texts)}\n"
                f"Your earlier decisions for this scene and what happened: {json.dumps(past)}\n"
                f"Below are {len(jpegs)} frames from the agent's own play in this scene while it pursued the current first target, taken after it had already spent a while there.")
        content = [{"type": "text", "text": text}]
        for i, jp in enumerate(jpegs):
            content.append({"type": "text", "text": f"Frame {i + 1}:"})
            content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jp).decode()}})
        content.append({"type": "text", "text": "Say what you see the avatar doing and what blocks it (seen), what it should move toward next and why (reason), then name ONE target: an id (name), the noun phrase as it looks on screen (phrase), and whether it replaces the current first target or is added as a target that takes over when visible (use). Answer in JSON."})
        body = {"messages": [{"role": "system", "content": "GAME BRIEF\n" + self.brief + "\n\n" + CORE}, {"role": "user", "content": content}],
                "temperature": 0.3, "max_tokens": 4096, "response_format": {"type": "json_schema", "json_schema": {"name": "target", "strict": True, "schema": SCHEMA}}}
        with urlopen(Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=600) as r:
            answer = json.load(r)
        choice = answer["choices"][0]
        if choice.get("finish_reason") != "stop":
            raise ValueError(f"incomplete answer: {choice.get('finish_reason')}")
        return json.loads(choice["message"]["content"]), answer.get("usage")

    def noun_text(self, name):
        import torch
        p = self.body / "nouns" / f"{name}.pt"
        return torch.load(p, weights_only=False, map_location="cpu").get("text", name) if p.exists() else name

    def teach(self, scene, decision, limit=1500):
        from couch.agent.label import fit, frames
        f, images, groups = frames(self.run, scene, limit)
        if len(f) < 100:
            return {"error": f"only {len(f)} frames of scene {scene}"}
        name = re.sub(r"[^a-z0-9_]", "_", decision["name"].lower())[:24]
        logp = self.labeler(images, decision["phrase"])
        report = fit(self.body, name, decision["phrase"], f, logp, groups)
        if report["seen"] < 0.05:
            return report | {"accepted": False, "why": "the vision model almost never sees this target in the scene's frames"}
        plan = self.plan()
        for s in plan["scenes"]:
            if s["name"] == scene:
                nouns = [n for n in s.get("nouns", []) if n != name]
                s["nouns"] = [name] + nouns[1:] if decision["use"] == "replace" and nouns else nouns + [name] if decision["use"] == "add" else [name]
        tmp = self.body / "plan.tmp"
        tmp.write_text(json.dumps(plan, indent=1))
        os.replace(tmp, self.body / "plan.json")
        return report | {"accepted": True, "plan": plan}

    def step(self, least=3, trial=6):
        plan = self.plan()
        led = ledger(self.run, plan)
        scene = frontier(led, least)
        if scene is None:
            return None
        nouns = next(s for s in plan["scenes"] if s["name"] == scene).get("nouns", [])
        current = nouns[0] if nouns else ""
        if len(trials(self.run, scene, current)) < trial:
            return {"scene": scene, "waiting": f"fewer than {trial} episodes have pursued {current or 'the default'} in {scene} for 20 decisions"}
        jpegs = stall_frames(self.run, scene, current)
        if len(jpegs) < 4:
            return None
        t0 = time.time()
        decision, usage = self.ask(scene, jpegs, led)
        result = self.teach(scene, decision)
        row = {"scene": scene, "ledger": led, "decision": decision, "result": {k: v for k, v in result.items() if k != "plan"}, "seconds": round(time.time() - t0, 1), "usage": usage}
        self.note(row)
        return row

    def loop(self, every=600, least=3):
        while not (self.run / "STOP").exists():
            t0 = time.time()
            try:
                row = self.step(least)
                print(json.dumps(row), flush=True)
            except Exception as error:
                self.note({"error": repr(error)})
                print(json.dumps({"error": repr(error)}), flush=True)
            while time.time() - t0 < every and not (self.run / "STOP").exists():
                time.sleep(5)
