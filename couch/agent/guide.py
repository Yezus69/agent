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
In each scene System 1 steers the avatar toward the targets you named for that scene: a small vision model
reads, on every frame, where a target is (left/middle/right/none) and how close the avatar is to it
(near/far/unknown), and System 1's learned map of how the stick moves things on screen chooses the pad.
Your job is to name what System 1 should move toward. You never press buttons and you never judge success:
progress is measured from the agent's own play (which scenes it reaches and how long it stays).
A good target is VISIBLE in the frames you are shown, lies on the way to the next step of the objective, and is
named as it looks on screen (a short noun phrase with colour and shape) so that it can be recognised in single
frames. The targets of a scene form an ordered CHAIN of waypoints along the route: System 1 pursues the LAST target
in the chain that is visible in the current frame, otherwise the first one. A winding route needs waypoints that are
each visible from where the previous one leads; a big landmark straight ahead is useless if a cliff or a gap lies in
between. When the agent already reaches a waypoint, extend the chain with the next one visible from there. If a
target did not help, say why and drop or replace it."""

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["seen", "reason", "new_name", "new_phrase", "chain"], "properties": {
    "seen": {"type": "string"}, "reason": {"type": "string"},
    "new_name": {"type": "string", "pattern": "^([a-z][a-z0-9_]{1,23})?$"}, "new_phrase": {"type": "string"},
    "chain": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 6}}}


def episodes(run, last=200):
    out = []
    for p in sorted((Path(run) / "episodes").glob("e??_?????.npz"), key=lambda p: p.stat().st_mtime)[-last:]:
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


def trials(run, scene, since, least=20):
    return [(p, [i for i, x in enumerate(scenes) if x == scene]) for p, scenes, _, _ in episodes(run, 400) if p.stat().st_mtime > since and scenes.count(scene) >= least]


def jpeg(path, i):
    z = np.load(path)
    return bytes(z["jpg"][z["off"][i]:z["off"][i + 1]])


def frontier_frames(run, scene, since, rare=8, common=4, seed=0):
    rows = []
    for p, idx in trials(run, scene, since):
        idx = idx[15:]
        z = np.load(p)["f"][idx].astype(np.float32)
        spread = z[:, 768:].reshape(len(idx), -1, 768).std(1).mean(1)
        rows += [(p, i, v / np.linalg.norm(v), s) for i, v, s in zip(idx, z[:, :768], spread)]
    if rows:
        cut = np.percentile([r[3] for r in rows], 40)
        rows = [r for r in rows if r[3] >= cut]
    if len(rows) < rare + common:
        return [], []
    F = np.stack([r[2] for r in rows])
    rng = np.random.default_rng(seed)
    ref = F[rng.choice(len(F), min(2000, len(F)), replace=False)]
    score = 1 - np.sort(F @ ref.T, 1)[:, -10:].mean(1)
    used, picked = {}, []
    for j in np.argsort(-score):
        gray = np.asarray(Image.open(io.BytesIO(jpeg(rows[j][0], rows[j][1]))).convert("L"), np.float32)
        if gray.std() < 40 or not 40 < gray.mean() < 190:
            continue
        if used.get(rows[j][0], 0) < 2:
            used[rows[j][0]] = used.get(rows[j][0], 0) + 1
            picked.append(int(j))
        if len(picked) == rare:
            break
    typical = [int(j) for j in rng.choice(np.argsort(score)[: len(score) // 2], common, replace=False)]
    return [jpeg(rows[j][0], rows[j][1]) for j in picked], [jpeg(rows[j][0], rows[j][1]) for j in typical]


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

    def noun_text(self, name):
        import torch
        p = self.body / "nouns" / f"{name}.pt"
        return torch.load(p, weights_only=False, map_location="cpu").get("text", name) if p.exists() else name

    def ask(self, scene, rare, typical, led):
        plan = self.plan()
        nouns = next(s for s in plan["scenes"] if s["name"] == scene).get("nouns", [])
        library = {p.stem: self.noun_text(p.stem) for p in sorted((self.body / "nouns").glob("*.pt"))}
        past = [{k: h.get(k) for k in ("decision", "result")} for h in self.history() if h.get("scene") == scene][-6:]
        text = (f"SCENE '{scene}' is the deepest scene the agent reaches regularly, and it rarely gets further.\n"
                f"Ledger of the agent's own recent episodes (no telemetry): {json.dumps(led)}\n"
                f"Current chain for this scene: {json.dumps([{n: library.get(n, n)} for n in nouns])}\n"
                f"Targets System 1 already knows (id: phrase): {json.dumps(library)}\n"
                f"Your earlier decisions for this scene and what happened: {json.dumps(past)}\n"
                f"Frames 1-{len(rare)} are the RAREST places the agent reached in this scene since the last change (its frontier, the farthest it gets); "
                f"frames {len(rare) + 1}-{len(rare) + len(typical)} are where it usually is.")
        content = [{"type": "text", "text": text}]
        for i, jp in enumerate(rare + typical):
            content.append({"type": "text", "text": f"Frame {i + 1}{' (frontier)' if i < len(rare) else ' (typical)'}:"})
            content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jp).decode()}})
        content.append({"type": "text", "text": "Say what you see the avatar doing at its frontier and what blocks it (seen) and what it should move toward next and why (reason). If a new target is needed, give its id (new_name) and the noun phrase as it looks on screen (new_phrase); otherwise leave both empty. Then give the full new chain for this scene as a list of ids (chain), using known ids and the new id. Answer in JSON."})
        body = {"messages": [{"role": "system", "content": "GAME BRIEF\n" + self.brief + "\n\n" + CORE}, {"role": "user", "content": content}],
                "temperature": 0.3, "max_tokens": 4096, "response_format": {"type": "json_schema", "json_schema": {"name": "target", "strict": True, "schema": SCHEMA}}}
        with urlopen(Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=600) as r:
            answer = json.load(r)
        choice = answer["choices"][0]
        if choice.get("finish_reason") != "stop":
            raise ValueError(f"incomplete answer: {choice.get('finish_reason')}")
        return json.loads(choice["message"]["content"]), answer.get("usage")

    def teach(self, scene, decision, limit=1500):
        report = {}
        name = re.sub(r"[^a-z0-9_]", "_", decision["new_name"].lower())[:24]
        if name and decision["new_phrase"].strip():
            from couch.agent.label import fit, frames
            f, images, groups = frames(self.run, scene, limit)
            if len(f) < 100:
                return {"error": f"only {len(f)} frames of scene {scene}"}
            report = fit(self.body, name, decision["new_phrase"], f, self.labeler(images, decision["new_phrase"]), groups)
        chain = [n for n in decision["chain"] if (self.body / "nouns" / f"{n}.pt").exists()]
        if not chain:
            return report | {"accepted": False, "why": "the chain names no known target"}
        plan = self.plan()
        for s in plan["scenes"]:
            if s["name"] == scene:
                s["nouns"] = chain
        tmp = self.body / "plan.tmp"
        tmp.write_text(json.dumps(plan, indent=1))
        os.replace(tmp, self.body / "plan.json")
        return report | {"accepted": True, "chain": chain}

    def step(self, least=3, trial=6, episode_seconds=420):
        plan = self.plan()
        led = ledger(self.run, plan)
        scene = frontier(led, least)
        if scene is None:
            return None
        edits = [h["wall"] for h in self.history() if h.get("scene") == scene and h.get("result", {}).get("accepted")]
        since = (max(edits) + episode_seconds) if edits else 0
        if len(trials(self.run, scene, since)) < trial:
            return {"scene": scene, "waiting": f"fewer than {trial} episodes with 20 decisions in {scene} since the last edit"}
        rare, typical = frontier_frames(self.run, scene, since)
        if not rare:
            return None
        t0 = time.time()
        decision, usage = self.ask(scene, rare, typical, led)
        result = self.teach(scene, decision)
        row = {"scene": scene, "ledger": led, "decision": decision, "result": result, "seconds": round(time.time() - t0, 1), "usage": usage}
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
