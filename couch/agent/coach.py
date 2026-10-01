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
Write a practice program that makes the hard step of this objective happen as often as possible.
Design for imperfect perception: the detectors are coarse (16-pixel grid) and can drop out or fire on look-alikes, and fine contact (standing on,
touching, being exactly above something) is not reliably visible. Prefer attempts that stay productive when perception is wrong, for example
repeating a whole interaction cycle in place a few times before re-aligning, and avoid steering on noisy signals during the precise moment.
Declare 2-8 tunable PARAMS with ranges; the harness tunes them on verified outcomes. No prose.
If the program needs to see something that has no fitted detector, name it in "objects" (short unambiguous names); System 1 then learns a
detector from your own boxes of its frames (typically 20-40 minutes) and it appears in see.objs under that name; until then it is absent.
Reply only JSON {{"source": "...", "why": "...", "objects": [<names>]}}.
"""
REVISE = """Improve the practice program using these verified attempts. Keep the same API.
Current source and per-version statistics: {versions}
Per-parameter bin success rates: {bins}
Contact sheet: each row shows up to 8 evenly spaced frames of one attempt, start to end; first four rows are the best attempts, last four the worst.
Rows and attempt log lines: {rows}
Each row's "trace" lists, per tick of that attempt, [t, me [x, y, score], objs {{name: [x, bottom, h, score]}}, pad sent [stick, buttons...], health (HUD power meter, -1 unknown)]; "damage" is the health lost during the attempt.
Check what interrupts the failed attempts (hazards, enemies, falls) in the sheet and traces; fitted detectors may include hazards.
Write a competing version; previous versions remain available.
"""


class Coach:
    def __init__(self, s2, brief, chain, buttons, effort="high"):
        self.s2, self.brief, self.chain, self.buttons, self.effort = s2, brief, chain, buttons, effort
        self.pool, self.pending, self.error = ThreadPoolExecutor(1), None, None

    def request(self, runner):
        if self.pending is not None:
            return
        conditions = [c["conditions"] for c in self.chain.chains] if self.chain is not None else []
        names = self.chain.names if self.chain is not None else []
        versions = json.loads(json.dumps([{k: x for k, x in v.items() if k != "sandbox"} for v in runner.versions]))
        text = WRITE.format(brief=self.brief, conditions=json.dumps(conditions), objects=json.dumps(names), buttons=json.dumps(self.buttons), api=API)
        self.pending = self.pool.submit(self.write, runner.run, text, versions)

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
            for j, v in enumerate(versions):
                v["mean_score"] = v["score"] / max(1, v["attempts"])
                for k, (lo, hi) in Sandbox(v["source"]).space.items():
                    for b in range(4):
                        group = [a for a in recent if a["scored"] and a["version"] == j and min(3, int(4 * (a["params"][k] - lo) / (hi - lo))) == b]
                        bins.append({"version": j, "param": k, "range": [lo + b * (hi - lo) / 4, lo + (b + 1) * (hi - lo) / 4], "n": len(group), "success": sum(a["outcome"] > 0 for a in group) / max(1, len(group))})
            candidates = sorted([a for a in recent if a["scored"] and (run / f"attempt_{a['id']}.jpg").exists()], key=lambda a: a["outcome"])
            selected = list(reversed(candidates[-4:])) + candidates[:4]
            images = [(a, cv2.imread(str(run / f"attempt_{a['id']}.jpg"))) for a in selected]
            selected = [a | {"trace": a.get("trace", [])[:60]} for a, img in images if img is not None]
            if selected:
                frames = [np.concatenate([img[..., ::-1] for _, img in images if img is not None], 0)]
            text += REVISE.format(versions=json.dumps(versions), bins=json.dumps(bins), rows=json.dumps(selected))
        for attempt in range(2):
            try:
                answer = self.s2.ask(text, frames, effort=self.effort).result(600)
                if not isinstance(answer, dict) or not isinstance(answer.get("source"), str) or not isinstance(answer.get("why"), str):
                    raise ValueError("reply must contain source and why strings")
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
