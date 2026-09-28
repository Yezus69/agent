import json
import time
from pathlib import Path

import cv2
import numpy as np

ASK = ("You are System 2 of an agent that plays Super Mario 64 through System 1, a fast controller that can bring Mario's FEET to a point on the screen and do a verb there: "
       "go (walk/run there), jump (arrive by jumping, e.g. onto something raised), pound (jump and ground-pound so the pound lands there). The game never waits for you: your answer "
       "arrives about 3 seconds after this frame and System 1 keeps tracking your point.\nTHE TASK: {task}\n{notes}This is the current frame ({w}x{h}). If something visible in this frame "
       "is where Mario should go next for the task, give the pixel where Mario's feet should end up (for jump or pound onto an object: the centre of its top surface) and the verb. "
       "For jump or pound onto a raised object also give base: the pixel where that object meets the ground below its top (null otherwise). "
       "If nothing visible is the next step, give point null; System 1 then keeps moving on its own learned habits, which already know the way around this level. "
       "A wrong point costs more than no point: give a point only if you are certain the thing is the specific object the task names (check the context the task describes, "
       "e.g. what it is attached to or next to); similar-looking objects, tiny distant shapes and guesses get point null. Name the visible evidence.")
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["target", "evidence", "point", "base", "verb", "why"],
          "properties": {"target": {"type": ["string", "null"]}, "evidence": {"type": "string"}, "point": {"type": ["array", "null"], "items": {"type": "number"}}, "base": {"type": ["array", "null"], "items": {"type": "number"}},
                         "verb": {"type": "string", "enum": ["go", "jump", "pound"]}, "why": {"type": "string"}}}


CHECK = ("Two copies of the same Super Mario 64 frame ({w}x{h}). The first is clean. The second has a thin magenta ring around a point that another call proposed as '{target}' for this task: {task}\n"
         "Look at the whole clean frame. Answer yes if the thing at the centre of the ring is that specific object. Answer no if it is a different object, or if the thing the task says it is attached to "
         "or next to is nowhere in this frame. A connection that is hidden or hard to see is fine when that neighbour itself is visible right beside it.")
YES = {"type": "object", "additionalProperties": False, "required": ["yes", "why"], "properties": {"yes": {"type": "boolean"}, "why": {"type": "string"}}}


def ringed(frame, pt, scale=2, r=30, t=2):
    big = cv2.resize(frame, (frame.shape[1] * scale, frame.shape[0] * scale), interpolation=cv2.INTER_NEAREST)
    mark = big.copy()
    cv2.circle(mark, (int(round(pt[0] * scale)), int(round(pt[1] * scale))), r, (255, 0, 255), t)
    return [big, mark]


class Director:
    def __init__(self, n, s2, task, log, every=40, scale=2, notes="", verify=False, shots=None):
        self.n, self.s2, self.task, self.log, self.every, self.scale, self.notes, self.verify = n, s2, task, log, every, scale, notes, verify
        self.last, self.pending, self.calls, self.answers, self.rejected = np.full(n, -10 ** 9), {}, 0, 0, 0
        self.shots, self.shot = Path(shots) if shots else None, {}
        if self.shots:
            self.shots.mkdir(parents=True, exist_ok=True)

    def want(self, i, tick):
        return i not in self.pending and tick - self.last[i] >= self.every

    def ask(self, i, frame, tick, feats=None):
        h, w = frame.shape[:2]
        text = ASK.format(task=self.task, notes=(self.notes + "\n") if self.notes else "", w=w * self.scale, h=h * self.scale)
        self.pending[i] = (self.s2.ask(text, [frame], schema=SCHEMA, key=f"dir{i}:{tick}", scale=self.scale), tick, time.time(), frame.copy() if self.verify else None, None, feats)
        self.last[i], self.calls = tick, self.calls + 1
        if self.shots:
            self.shot[i] = (f"{self.calls:06d}_e{i:02d}_t{int(tick):05d}.jpg", frame.copy())

    def ready(self):
        out = []
        for i, (f, tick, t0, frame, first, feats) in list(self.pending.items()):
            if not f.done():
                continue
            del self.pending[i]
            try:
                a = f.result()
            except Exception:
                a = None
            if first is not None:
                ok = isinstance(a, dict) and a.get("yes") is True
                with open(self.log, "a") as fh:
                    fh.write(json.dumps({"env": int(i), "tick": int(tick), "secs": round(time.time() - t0, 2), "check": a}) + "\n")
                self.rejected += not ok
                if ok:
                    self.answers += 1
                    out.append((i, tick) + first + (feats,))
                continue
            pt = base = None
            if isinstance(a, dict) and isinstance(a.get("point"), list) and len(a["point"]) == 2:
                pt = np.array(a["point"], float) / self.scale
                if isinstance(a.get("base"), list) and len(a["base"]) == 2:
                    base = np.array(a["base"], float) / self.scale
            name, img = self.shot.pop(i, (None, None))
            if img is not None:
                cv2.imwrite(str(self.shots / name), np.ascontiguousarray(img[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 90])
            with open(self.log, "a") as fh:
                fh.write(json.dumps({"env": int(i), "tick": int(tick), "secs": round(time.time() - t0, 2), "answer": a, "shot": name}) + "\n")
            if pt is not None and frame is not None:
                what = a.get("target")
                h, w = frame.shape[:2]
                self.pending[i] = (self.s2.ask(CHECK.format(w=w * 2, h=h * 2, target=what, task=self.task), ringed(frame, pt), schema=YES, key=f"chk{i}:{tick}", scale=1), tick, t0, None, (pt, a.get("verb", "go"), what, base), feats)
                continue
            self.answers += pt is not None
            out.append((i, tick, pt, (a or {}).get("verb", "go"), (a or {}).get("target"), base, feats))
        return out

    def reset(self, i):
        self.pending.pop(i, None)
        self.shot.pop(i, None)
        self.last[i] = -10 ** 9

    def stats(self):
        return {"dir_calls": self.calls, "dir_points": self.answers, "dir_rejected": self.rejected} | self.s2.stats()
