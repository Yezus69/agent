import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from couch.agent.program import API, Sandbox

WRITE = """{brief}
Objective chain: {conditions}
Fitted objects: {objects}
Controller button names: {buttons}
{api}
Write a practice program that makes the hard step of this objective happen as often as possible, and that carries the objective through to the
end: once the hard step has worked (the next visible condition holds), it steers to the reward or exit that the objective names (using the fitted
detectors) and collects it, instead of handing control back. After the hard step the objects the program relied on may vanish or change
(sink, break, open), so when() must still engage while the reward is reachable or visible; remember progress in mem across ticks of one attempt.
Design for imperfect perception: the detectors are coarse (16-pixel grid) and can drop out or fire on look-alikes, and fine contact (standing on,
touching, being exactly above something) is not reliably visible. Prefer attempts that stay productive when perception is wrong, for example
repeating a whole interaction cycle in place a few times before re-aligning, and avoid steering on noisy signals during the precise moment.
Many objectives need the same interaction several times in a row (hits, presses, stomps); once the program is in position, keep repeating the
full cycle in place until the objective's next visible condition holds or the position is clearly lost, rather than stopping after a fixed count.
Declare 2-8 tunable PARAMS with ranges; the harness tunes them on verified outcomes. No prose.
If the program needs to see something that has no fitted detector, name it in "objects" (short unambiguous names); System 1 then learns a
detector from your own boxes of its frames (typically 20-40 minutes) and it appears in see.objs under that name; until then it is absent.
Reply only JSON {{"source": "...", "why": "...", "objects": [<names>], "notes": "<at most 80 words for your future self: what you have learned about this objective, what worked, what did not, what to try next>"}}.
"""
REVISE = """Improve the practice program using these verified attempts. Keep the same API.
Per-version statistics (sources only for the live, best and newest versions; you wrote the others earlier): {versions}
Per-parameter bin success rates: {bins}
Contact sheet: each row shows up to 8 evenly spaced frames of one attempt, start to end; first four rows are the best attempts, last four the worst.
Rows and attempt log lines: {rows}
Each row's "trace" lists, per tick of that attempt, [t, me [x, y, score], objs {{name: [x, bottom, h, score]}}, pad sent [stick, buttons...], health (HUD power meter, -1 unknown)]; "damage" is the health lost during the attempt.
Check what interrupts the failed attempts (hazards, enemies, falls) in the sheet and traces; fitted detectors may include hazards.
Per fitted object, how recent attempts went when that object came within 40 px of the avatar versus never: {effects}
Write a competing version; previous versions remain available.
"""


def effects(attempts, near=40.0):
    out = {}
    for a in attempts:
        close = {}
        for row in a.get("trace") or []:
            me, objs = row[1], row[2]
            if not me:
                continue
            for name, (x, bottom, h, score) in objs.items():
                if score >= 0.3:
                    d = ((x - me[0]) ** 2 + ((bottom - h / 2) - (me[1] - 10)) ** 2) ** 0.5
                    close[name] = min(close.get(name, 1e9), d)
        names = set(out) | set(close)
        for name in names:
            k = "near" if close.get(name, 1e9) <= near else "never"
            g = out.setdefault(name, {"near": [0, 0, 0], "never": [0, 0, 0]})[k]
            g[0] += 1
            g[1] += a.get("damage", 0) > 0
            g[2] += a.get("outcome", 0) > 0
    return {n: {k: {"attempts": v[0], "damaged": round(v[1] / max(v[0], 1), 2), "won": round(v[2] / max(v[0], 1), 2)} for k, v in g.items()} for n, g in out.items()}


def compact(runner, show=8):
    live, top = set(runner.live()), runner.top()
    pool = [j for j, v in enumerate(runner.versions) if v.get("sandbox") is not None]
    rate = {j: (top[j] + 1) / (runner.versions[j]["attempts"] + 2) for j in pool}
    order = sorted(pool, key=lambda j: -rate[j])
    shown = set(order[:3]) | set(pool[-1:]) | set([j for j in order if j in live][:show - 4])
    out = []
    for j in pool:
        v = runner.versions[j]
        row = {"version": j, "live": j in live, "attempts": v["attempts"], "wins": v["wins"], "top_tier": top[j], "mean_score": v["score"] / max(1, v["attempts"]), "hist": v["hist"],
               "space": v["sandbox"].space, "params": {k: [round(m, 4), round(sd, 4)] for k, m, sd in zip(v["sandbox"].space, v["mean"], v["std"])}}
        if j in shown:
            row["source"] = v["source"]
        out.append(row)
    return out


class Coach:
    def __init__(self, s2, brief, chain, buttons, effort="high", turns=6):
        self.s2, self.brief, self.chain, self.buttons, self.effort = s2, brief, chain, buttons, effort
        self.pool, self.pending, self.error = ThreadPoolExecutor(1), None, None
        self.tid, self.turn, self.turns, self.notes = None, 0, turns, None

    def request(self, runner):
        if self.pending is not None:
            return
        if self.notes is None:
            path = runner.run / "notes.json"
            self.notes = json.loads(path.read_text()).get("notes", "") if path.exists() else ""
        conditions = [c["conditions"] for c in self.chain.chains] if self.chain is not None else []
        names = self.chain.names if self.chain is not None else []
        versions = json.loads(json.dumps(compact(runner)))
        text = WRITE.format(brief=self.brief, conditions=json.dumps(conditions), objects=json.dumps(names), buttons=json.dumps(self.buttons), api=API)
        self.pending = self.pool.submit(self.write, runner.run, text, versions)

    def ask(self, base, frames):
        for _ in range(2):
            text = base
            if self.tid is None or self.turn >= self.turns:
                self.tid, self.turn = self.s2.thread(), 0
                if self.notes:
                    text = f"Your notes from earlier revisions of this objective: {self.notes}\n\n" + base
            self.turn += 1
            try:
                answer = self.s2.ask(text, frames, thread=self.tid, effort=self.effort).result(getattr(self.s2, "timeout", 540) + 60)
            except Exception:
                answer = None
            if answer is not None:
                return answer
            self.tid = None
        return None

    def write(self, run, text, versions):
        frames = []
        if versions:
            rows = {}
            if (run / "program.jsonl").exists():
                with (run / "program.jsonl").open() as f:
                    for line in deque(f, maxlen=1500):
                        if line.endswith("\n"):
                            a = json.loads(line)
                            rows[a["id"]] = a
            recent = list(rows.values())[-200:]
            bins = []
            for v in versions:
                j = v["version"]
                for k, (lo, hi) in v.pop("space").items():
                    if "source" not in v:
                        continue
                    for b in range(4):
                        group = [a for a in recent if a["scored"] and a["version"] == j and min(3, int(4 * (a["params"][k] - lo) / (hi - lo))) == b]
                        bins.append({"version": j, "param": k, "range": [lo + b * (hi - lo) / 4, lo + (b + 1) * (hi - lo) / 4], "n": len(group), "success": sum(a["outcome"] > 0 for a in group) / max(1, len(group))})
            candidates = sorted([a for a in recent if a["scored"] and (run / f"attempt_{a['id']}.jpg").exists()], key=lambda a: a["outcome"])
            selected = list(reversed(candidates[-4:])) + candidates[:4]
            images = [(a, cv2.imread(str(run / f"attempt_{a['id']}.jpg"))) for a in selected]
            selected = [a | {"trace": a.get("trace", [])[:60]} for a, img in images if img is not None]
            if selected:
                frames = [np.concatenate([img[..., ::-1] for _, img in images if img is not None], 0)]
            text += REVISE.format(versions=json.dumps(versions), bins=json.dumps(bins), rows=json.dumps(selected), effects=json.dumps(effects(recent)))
        for attempt in range(2):
            try:
                answer = self.ask(text, frames)
                if not isinstance(answer, dict) or not isinstance(answer.get("source"), str):
                    raise ValueError("reply must contain a source string")
                Sandbox(answer["source"])
                return answer
            except Exception as e:
                text += f"\nCompilation/reply error: {type(e).__name__}: {e}. Return corrected JSON."
        raise ValueError(text.split("Compilation/reply error:")[-1])

    def poll(self, runner):
        if self.pending is not None and self.pending.done():
            future, self.pending = self.pending, None
            try:
                answer = future.result()
                runner.add(answer["source"])
                if isinstance(answer.get("notes"), str) and answer["notes"].strip():
                    self.notes = " ".join(answer["notes"].split())[:800]
                    runner.writer.submit((runner.run / "notes.json").write_text, json.dumps({"notes": self.notes}))
                for name in answer.get("objects") or []:
                    if isinstance(name, str) and name.strip() and self.chain is not None and hasattr(self.chain, "lab") and name.strip() not in self.chain.names:
                        self.chain.lab.want(" ".join(name.split())[:80])
                runner.writer.submit((runner.run / f"program_{len(runner.versions) - 1}.json").write_text, json.dumps(answer))
                self.error = None
            except Exception as e:
                self.error = str(e)

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.s2.close()
