import json
import time

import numpy as np

ASK = ("You are System 2 of an agent that plays Super Mario 64 through System 1, a fast controller that can bring Mario's FEET to a point on the screen and do a verb there: "
       "go (walk/run there), jump (arrive by jumping, e.g. onto something raised), pound (jump and ground-pound so the pound lands there). The game never waits for you: your answer "
       "arrives about 3 seconds after this frame and System 1 keeps tracking your point.\nTHE TASK: {task}\n{notes}This is the current frame ({w}x{h}). If something visible in this frame "
       "is where Mario should go next for the task, give the pixel where Mario's feet should end up (for jump or pound onto an object: the centre of its top surface) and the verb. "
       "If nothing visible is the next step, give point null; System 1 then keeps moving on its own learned habits, which already know the way around this level. "
       "A wrong point costs more than no point: give a point only if you are certain the thing is the specific object the task names (check the context the task describes, "
       "e.g. what it is attached to or next to); similar-looking objects, tiny distant shapes and guesses get point null. Name the visible evidence.")
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["target", "evidence", "point", "verb", "why"],
          "properties": {"target": {"type": ["string", "null"]}, "evidence": {"type": "string"}, "point": {"type": ["array", "null"], "items": {"type": "number"}}, "verb": {"type": "string", "enum": ["go", "jump", "pound"]}, "why": {"type": "string"}}}


class Director:
    def __init__(self, n, s2, task, log, every=40, scale=2, notes=""):
        self.n, self.s2, self.task, self.log, self.every, self.scale, self.notes = n, s2, task, log, every, scale, notes
        self.last, self.pending, self.calls, self.answers = np.full(n, -10 ** 9), {}, 0, 0

    def want(self, i, tick):
        return i not in self.pending and tick - self.last[i] >= self.every

    def ask(self, i, frame, tick):
        h, w = frame.shape[:2]
        text = ASK.format(task=self.task, notes=(self.notes + "\n") if self.notes else "", w=w * self.scale, h=h * self.scale)
        self.pending[i] = (self.s2.ask(text, [frame], schema=SCHEMA, key=f"dir{i}:{tick}", scale=self.scale), tick, time.time())
        self.last[i], self.calls = tick, self.calls + 1

    def ready(self):
        out = []
        for i, (f, tick, t0) in list(self.pending.items()):
            if not f.done():
                continue
            del self.pending[i]
            try:
                a = f.result()
            except Exception:
                a = None
            pt = None
            if isinstance(a, dict) and isinstance(a.get("point"), list) and len(a["point"]) == 2:
                pt = np.array(a["point"], float) / self.scale
            with open(self.log, "a") as fh:
                fh.write(json.dumps({"env": int(i), "tick": int(tick), "secs": round(time.time() - t0, 2), "answer": a}) + "\n")
            self.answers += pt is not None
            out.append((i, tick, pt, (a or {}).get("verb", "go"), (a or {}).get("target")))
        return out

    def reset(self, i):
        self.pending.pop(i, None)
        self.last[i] = -10 ** 9

    def stats(self):
        return {"dir_calls": self.calls, "dir_points": self.answers} | self.s2.stats()
