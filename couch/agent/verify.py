import collections
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from couch.agent.s2 import S2

KINDS = ("arrival", "program", "pound", "star", "milestone")

PROMPT32 = ("You are verifying the outcome of one attempted task in a video game using only the supplied images, which are ordered in time. "
            "Image 1 is a BEFORE view taken shortly before the attempt started; image 2 is the REFERENCE at the start of the attempt; the rest are observations during and just after it. "
            "Step 1, the destination test, which is about the WORDS of the task only, not about what these images happen to show. The task is checkable if it names ONE destination a player could recognise on sight and tell apart from its surroundings: a specific object or structure, or a specific part of one (a door, a painting, a sign, a tree, a post, a box, a coin, a platform, a staircase, a bridge, a ramp, the near or far end or the top of a named bridge or ramp, the landing at the top of a named lift or elevator, a doorway, a marked spot), and the place to stand is ON or AT that thing itself. "
            "The task is NOT checkable, and you must set concrete to false and return unresolved, when the place to stand is generic terrain (sand, grass, dirt, a path, a bend, a fork, a shore, a bank, a slope, an open area, a floor) even if the phrase mentions a landmark only to locate it ('the sandy bend around the castle wall', 'the sandy fork with the wall behind it', 'the path beside the fence', 'grass below the tree', 'the shore left of the slab', 'open grass beyond X', 'away from Y', 'to the left along the bank'): if the destination would still be satisfied by standing on the same kind of ground a few steps away, it is not checkable. If in doubt, it is not checkable. "
            "Step 2, only for a checkable task. First the already-true check: look at the BEFORE and REFERENCE images for the named place itself; if the character is already on it, at it, or inside it (for example already inside the room or area the task says to enter), set already_true to true and return unresolved, unless the character clearly leaves it and comes back later. "
            "Then completion: the character's body actually arrived at the destination AFTER the reference image, standing on or right at it. If the destination is to be entered or passed through (a painting, a door, a doorway, a pipe, a portal), completion requires an ACTUAL SCENE CHANGE in a later image: a new area, a course title or selection screen, or a fade to black right after reaching it; jumping at it, touching it, opening it, or standing in front of it with the same scene afterwards is failure, not completion. Heading toward the destination, seeing it, or being near it is not arrival. "
            "If the task is checkable but the named destination never appears in the images, that means the character did not get there: return failure (not unresolved), unless the images are too few or too dark to tell. "
            "Distinguish the body being supported on a surface from jumping past it, hanging below it, standing underneath it, or standing on another nearby surface that looks similar (a moving platform is not a bridge; a lower platform is not an upper landing); if the frames do not let you tell the named destination apart from a look-alike, return unresolved. "
            "Do not infer completion from the camera moving or from an animation alone. A later fall or death does not erase an earlier completion, but a completion that appears only after a death, respawn, or reset does not count (continuity reset). "
            "First describe each image briefly in order in observations. Then give the destination you identified from the task text (or 'none'), then decide. Return failure when the task is checkable and the interval clearly does not complete it; return unresolved when the task is not checkable, already true, or when occlusion, missing intermediate evidence, an ambiguous surface, or a continuity break prevents a reliable decision. "
            "event_interval brackets the last not-yet-completed image and the first clearly completed image (1-based image numbers), [0,0] if no success. evidence_frames are actual image numbers. Return only the requested JSON.")

LOWER = ("This task also asks for the named object to be pounded or pressed down. Besides the verdict, answer lowered about the named object itself: compare its height, and how much of it sticks out of the ground, against fixed surroundings (the ground around it, walls, fences, the horizon) in the reference image and in the later images. "
         "lowered is yes only if the object itself visibly sank, was pushed deeper into the ground or got shorter after the reference image; no if it keeps the same height in the later images where it is clearly visible; unclear if it is out of view, occluded, too small to judge, or a camera change prevents the comparison. The camera or the character moving is not the object moving.")

STAR = ("You are verifying one claimed collection of a goal item in a video game using only the supplied images, which are ordered in time. "
        "Image 1 is a BEFORE view taken shortly before the claimed moment; image 2 is the REFERENCE; the rest are observations that run through a fade to black or a scene change and just after it. "
        "The words of the claim name the item (for example a star, a key, a trophy, a jewel); judge that item only. "
        "Collection needs the game's own visible response in these images: the character touches or grabs the item and the game then celebrates it (a victory pose or dance, the item held up, a banner or message saying the item was obtained), or an on-screen counter of that item shows a higher number afterwards than before. "
        "The item being visible, the character being near it, under it or jumping at it, or the item appearing or moving is not collection. "
        "Separately check for a death before the fade or scene change: the character losing its last health, falling into a pit, the void or deep water, being crushed or burned, a death or lost-life animation, a game-over or lives screen, or a lives counter that drops. If any of these comes before the fade or scene change, set died to yes: a fade after a death is a respawn, never a reward, even if the item was visible. "
        "collected is yes only with that direct evidence, no when the images clearly show the item was not obtained (it is still in place, or nothing was celebrated before the fade), unclear when occlusion, darkness or missing frames prevent a decision; died is yes, no or unclear in the same way. counter gives the item counter values you can read before and after, or 'none'. "
        "Do not infer collection from the camera moving, from a fade alone, or from a scene change alone: many games fade on death, on entering a door, or on leaving an area. A collection that appears only after a death, respawn, or reset does not count (continuity reset). "
        "First describe each image briefly in order in observations. Then decide: verdict success only if collected is yes and died is no; failure if collected is no or died is yes; unresolved otherwise. evidence_frames are actual image numbers. Return only the requested JSON.")

MILE = ("You are verifying one claimed goal event in a video game using only the supplied images, which are ordered in time. "
        "Image 1 is a BEFORE view taken shortly before the claimed moment; image 2 is the REFERENCE; the rest are observations during and just after it. "
        "The words of the claim name the event (for example an opponent or boss defeated, thrown, knocked out or staggered, a gate opened, an item awarded); judge that event only. "
        "The event happened only with the game's own visible response in these images: the named opponent visibly defeated, thrown, knocked down or removed, its health bar emptied or shortened, "
        "a banner, message or victory pose, an item or reward appearing because of it, or an on-screen counter changing because of it. The character being near the opponent or attacking at it is not the event. "
        "Separately check for a death of the player's character in these images (losing its last health, a death or lost-life animation, a game-over screen); set died to yes if it comes before the event. "
        "happened is yes only with that direct evidence, no when the images clearly show it did not happen, unclear when occlusion, darkness or missing frames prevent a decision. A response that appears only after a death, respawn or reset does not count (continuity reset). "
        "First describe each image briefly in order in observations. Then decide: verdict success only if happened is yes and died is no; failure if happened is no or died is yes; unresolved otherwise. evidence_frames are actual image numbers. Return only the requested JSON.")

LIFE = ("You are verifying which destinations a player's character reached during one life in a video game, using only one contact sheet of numbered frames in time order (frame 1 is the earliest; each frame's number is in its top-left corner). Judge each route phrase separately, in the order given. "
        "Step 1, the destination test, which is about the WORDS of the phrase only, not about what the frames happen to show. A phrase is checkable if it names ONE destination a player could recognise on sight and tell apart from its surroundings: a specific object or structure, or a specific part of one (a door, a painting, a sign, a tree, a post, a box, a coin, a platform, a staircase, a bridge, a ramp, the near or far end or the top of a named bridge or ramp, the landing at the top of a named lift or elevator, a doorway, a marked spot, an item to touch), and the place to stand is ON or AT that thing itself. "
        "It is NOT checkable, and you must set checkable to false, when the place to stand is generic terrain (sand, grass, dirt, a path, a bend, a fork, a shore, a bank, a slope, an open area, a field, a floor) even if the phrase mentions a landmark only to locate it ('grass below the tree', 'the shore left of the slab', 'open grass beyond X', 'away from Y'): if the destination would still be satisfied by standing on the same kind of ground a few steps away, it is not checkable. If in doubt, it is not checkable. "
        "Step 2, only for a checkable phrase: reached is yes only if some frame clearly shows the character's body standing on or right at that destination, or, for something to be entered or passed through (a painting, a door, a doorway, a pipe, a portal), going into it followed by an actual scene change, or, for an item to touch, the game's visible response to collecting it. Heading toward it, seeing it, being near it, jumping past it, hanging below it, standing underneath it, or standing on another nearby surface that looks similar (a moving platform is not a bridge; a lower platform is not an upper landing) is not reaching it. "
        "reached is no when the frames show that the character never got there, including when the destination never appears; unclear when occlusion, darkness, too few frames, or a look-alike surface prevents a reliable decision. first_image is the number of the first frame in which the character is clearly at the destination, and 0 unless reached is yes. "
        "A later fall or death does not erase an earlier arrival. Do not infer arrival from the camera moving, from an animation alone, or from what may have happened between two frames. "
        "First describe each frame briefly in order in observations. Then answer for every phrase in the given order. Return only the requested JSON.")

ENUM = {"type": "string", "enum": ["yes", "no", "unclear"]}


def life_schema(n, k):
    row = {"type": "object", "properties": {"destination": {"type": "string"}, "checkable": {"type": "boolean"}, "reached": ENUM, "first_image": {"type": "integer"}, "evidence": {"type": "string"}},
           "required": ["destination", "checkable", "reached", "first_image", "evidence"], "additionalProperties": False}
    p = {"observations": {"type": "array", "items": {"type": "string"}, "minItems": n, "maxItems": n}, "phrases": {"type": "array", "items": row, "minItems": k, "maxItems": k}, "reason": {"type": "string"}}
    return {"type": "object", "properties": p, "required": list(p), "additionalProperties": False}


def life_text(phrases, secs):
    return ("Route phrases, in order:\n" + "\n".join(f"{k + 1}. \"{p}\"" for k, p in enumerate(phrases)) +
            f"\nThe image is one contact sheet of {len(secs)} numbered frames from one life of the character, in time order. Times in seconds from frame 1: {[round(s, 1) for s in secs]}.")


def life_decide(ans, ticks, k):
    rows = ans.get("phrases") if isinstance(ans, dict) else None
    if not isinstance(rows, list) or len(rows) != k:
        return "abstain", {"reached": [False] * k, "first_tick": [-1] * k, "abstain": [True] * k, "evidence": ["no answer"] * k}
    reached, first, skip, ev = [], [], [], []
    for r in rows:
        f, said = int(r.get("first_image") or 0), r.get("reached")
        ok = bool(r.get("checkable")) and (said == "no" or (said == "yes" and 1 <= f <= len(ticks)))
        reached.append(ok and said == "yes")
        first.append(ticks[f - 1] if reached[-1] else -1)
        skip.append(not ok)
        ev.append(f"[{r.get('destination', '')}] {said}: {r.get('evidence', '')}")
    return ("abstain" if all(skip) else "achieved" if any(reached) else "failed"), {"reached": reached, "first_tick": first, "abstain": skip, "evidence": ev}


def schema(n, kind):
    obs = {"type": "array", "items": {"type": "string"}, "minItems": n, "maxItems": n}
    tail = {"evidence_frames": {"type": "array", "items": {"type": "integer"}, "minItems": 0, "maxItems": 5}, "continuity": {"type": "string", "enum": ["continuous", "task_transition", "reset", "uncertain"]}}
    tail |= {"lowered": ENUM} if kind == "pound" else {}
    tail |= {"verdict": {"type": "string", "enum": ["success", "failure", "unresolved"]}, "reason": {"type": "string"}}
    if kind == "star":
        p = {"observations": obs, "item": {"type": "string"}, "collected": ENUM, "died": ENUM, "counter": {"type": "string"}} | tail
    elif kind == "milestone":
        p = {"observations": obs, "event": {"type": "string"}, "happened": ENUM, "died": ENUM} | tail
    else:
        p = {"observations": obs, "destination": {"type": "string"}, "concrete": {"type": "boolean"}, "already_true": {"type": "boolean"}, "event_interval": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2}} | tail
    return {"type": "object", "properties": p, "required": list(p), "additionalProperties": False}


def text(kind, intent, expect, secs, at=0.0):
    ex = f" The player's own stated expectation for this attempt was: \"{expect}\"." if expect else ""
    times = f"Times in seconds relative to the reference: {[round(s, 1) for s in secs]}."
    if kind == "milestone":
        head = f"Claim: this goal event happened: \"{intent}\".{ex} There are {len(secs)} images. Image 1 is BEFORE, image 2 is the REFERENCE. {times}"
    elif kind == "star":
        head = f"Claim: the player collected this: \"{intent}\".{ex} There are {len(secs)} images. Image 1 is BEFORE, image 2 is the REFERENCE. The fade or scene change was detected near time {at:.1f} s. {times}"
    else:
        head = f"Task: get to or do this: \"{intent}\".{ex} There are {len(secs)} images. Image 1 is BEFORE, image 2 is the REFERENCE (start). {times}" + (" " + LOWER if kind == "pound" else "")
    return head + "\n" + "\n".join(f"Image {i + 1}, time {s:.1f} s:" for i, s in enumerate(secs))


def verdict3(ans, ticks):
    if not isinstance(ans, dict):
        return "abstain", {"evidence": "no answer", "interval": None, "continuity": None}
    out = {"success": "achieved", "failure": "failed"}.get(ans.get("verdict"), "abstain")
    if not ans.get("concrete") or ans.get("already_true") or (out == "achieved" and ans.get("continuity") == "reset"):
        out = "abstain"
    iv = [ticks[int(i) - 1] if 1 <= int(i) <= len(ticks) else None for i in ans.get("event_interval") or [0, 0]]
    return out, {"evidence": f"[{ans.get('destination', '')}] " + (ans.get("reason") or "") + " | frames " + ",".join(str(i) for i in ans.get("evidence_frames", [])), "interval": iv,
                 "continuity": ans.get("continuity"), "already_true": bool(ans.get("already_true")), "concrete": bool(ans.get("concrete")), "raw": ans.get("verdict")}


def decide(kind, ans, ticks, fade=None):
    if kind == "milestone":
        if not isinstance(ans, dict):
            return "abstain", {"evidence": "no answer"}
        got, died, v = ans.get("happened"), ans.get("died"), ans.get("verdict")
        out = "failed" if died == "yes" or got == "no" or v == "failure" else "achieved" if v == "success" and got == "yes" and died == "no" and ans.get("continuity") != "reset" else "abstain"
        return out, {"evidence": f"[{ans.get('event', '')}] " + (ans.get("reason") or ""), "happened": got, "died": died, "continuity": ans.get("continuity"), "raw": v}
    if kind != "star":
        out, info = verdict3(ans, ticks)
        if kind == "pound":
            low = ans.get("lowered") if isinstance(ans, dict) else None
            out = "abstain" if info["continuity"] == "reset" else {"yes": "achieved", "no": "failed"}.get(low, "abstain")
            info |= {"lowered": low, "arrival": info.get("raw")}
        return out, info
    if not isinstance(ans, dict):
        return "abstain", {"evidence": "no answer", "fade": fade}
    got, died, v = ans.get("collected"), ans.get("died"), ans.get("verdict")
    out = "failed" if died == "yes" or got == "no" or v == "failure" else "achieved" if v == "success" and got == "yes" and died == "no" and fade and ans.get("continuity") != "reset" else "abstain"
    return out, {"evidence": f"[{ans.get('item', '')}] counter {ans.get('counter', '')}; " + (ans.get("reason") or ""), "collected": got, "died": died, "fade": fade, "continuity": ans.get("continuity"), "raw": v}


def dark(jpg):
    im = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_4)
    return im is not None and float(im.mean()) < 12


def sheet(ims, secs, head, path, cols=5):
    h, w = ims[0].shape[:2]
    out = np.zeros((-(-len(ims) // cols) * h + 24, cols * w, 3), np.uint8)
    for k, (im, s) in enumerate(zip(ims, secs)):
        y, x = 24 + k // cols * h, k % cols * w
        out[y:y + h, x:x + w] = cv2.resize(im, (w, h)) if im.shape[:2] != (h, w) else im
        cv2.rectangle(out, (x, y), (x + 92, y + 26), (0, 0, 0), -1)
        cv2.putText(out, f"{k + 1} {s:+.1f}s", (x + 3, y + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(out, head[:220], (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), np.ascontiguousarray(out[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 80])


class Bucket:
    def __init__(self, per_min, clock=time.monotonic):
        self.rate, self.size, self.clock = per_min / 60.0, max(3.0, per_min / 6.0), clock
        self.level, self.t = self.size, clock()

    def take(self, keep=0):
        now = self.clock()
        self.level, self.t = min(self.size, self.level + (now - self.t) * self.rate), now
        if self.level < 1 + keep:
            return False
        self.level -= 1
        return True


KEEP, FLY, IDCAP = {"near": 2, "ontop": 1, "effect": -1, "identify": 3}, {"identify": 1}, 6
PARTLY = "partly"


def answer(a):
    if isinstance(a, dict) and ("yes" in a or "landed" in a):
        return bool(a["yes"] if "yes" in a else a["landed"])
    return {"yes": True, "partly": PARTLY, "no": False}.get(a.get("answer")) if isinstance(a, dict) else None


def word(v):
    return PARTLY if v == PARTLY else {True: "yes", False: "no", None: "none"}[v]
LUNA_BASE = "You judge screenshots of a video game. Answer only with the requested JSON. Never run commands, never read or write files."


class Luna:
    def __init__(self, run, model="gpt-6-luna", cap=60, flight=6, timeout=20.0, client=None, clock=time.monotonic, every=600.0, kinds=("arrive", "near", "ontop", "effect"), fx=None, fx_flight=3, fx_timeout=90.0):
        from couch.agent.player import CHECKS
        self.run, self.timeout, self.flight, self.clock, self.every, self.schema, self.kinds = Path(run), timeout, flight, clock, every, CHECKS, set(kinds)
        self.s2 = client or S2(model=model, effort="low", instructions="Answer only with the requested JSON.", base=LUNA_BASE, workers=flight, limit=flight, timeout=timeout, max_weekly=99, log=str(self.run / "luna_s2.jsonl"))
        self.sx = S2(model=fx, effort="low", instructions="Answer only with the requested JSON.", base=LUNA_BASE, workers=fx_flight, limit=fx_flight, timeout=fx_timeout, max_weekly=99, log=str(self.run / "effect_s2.jsonl")) if isinstance(fx, str) and fx else fx or None
        self.fx_flight, self.fx_timeout, self.fxsecs = fx_flight, fx_timeout, []
        self.bucket, self.pend, self.counts, self.secs, self.metered, self.answers, self.took, self.idents = Bucket(cap, clock), [], collections.Counter(), [], clock(), {}, {}, collections.deque()
        self.log = open(self.run / "luna.jsonl", "a")

    def client(self, kind):
        return self.sx if kind in ("effect", "attempt", "identify") and self.sx is not None else self.s2

    def room(self, kind):
        if kind not in self.kinds:
            return "off"
        c, now = self.client(kind), self.clock()
        while self.idents and now - self.idents[0] >= 60:
            self.idents.popleft()
        if sum(p[6] is c for p in self.pend) >= (self.flight if c is self.s2 else self.fx_flight) - FLY.get(kind, 0):
            return "flight"
        return "cool" if c.cooling() else "cap" if kind == "identify" and len(self.idents) >= IDCAP else None

    def ask(self, kind, mid, body, tick, frame, text, schema=None):
        if kind not in self.kinds:
            return False
        c, why = self.client(kind), self.room(kind)
        why = why or (None if c is not self.s2 or self.bucket.take(KEEP.get(kind, 0)) else "cap")
        if why:
            self.counts["skip"] += 1
            with open(self.run / "events.jsonl", "a") as fh:
                fh.write(json.dumps({"tick": int(tick), "env": int(body), "kind": "luna_skip", "check": kind, "why": why}) + "\n")
            return False
        frames = list(frame) if isinstance(frame, (list, tuple)) else [frame]
        tmo = self.timeout if c is self.s2 else self.fx_timeout
        self.pend.append((mid, kind, int(body), int(tick), self.clock(), c.ask(text, frames, schema=schema or self.schema, key=f"{kind}:{mid}", timeout=tmo), c, tmo))
        if kind == "identify":
            self.idents.append(self.clock())
            self.counts["identify"] += 1
        self.counts["asks" if c is self.s2 else "fx_asks"] += 1
        return True

    def busy(self, kind, body):
        return any(p[1] == kind and p[2] == body for p in self.pend)

    def verdicts(self, kinds):
        now, out, left = self.clock(), [], []
        for p in self.pend:
            mid, kind, body, tick, t0, f, c, tmo = p
            if kind not in kinds or not (f.done() or now - t0 > tmo + 2):
                left.append(p)
                continue
            try:
                a = f.result() if f.done() else None
            except Exception:
                a = None
            yes = answer(a)
            if isinstance(a, dict) and len(a) > 1:
                self.answers[mid] = a
            if kind in ("attempt", "identify"):
                self.took[mid] = round(now - t0, 2)
            self.counts[word(yes)] += 1
            (self.secs if c is self.s2 else self.fxsecs).append(now - t0)
            self.log.write(json.dumps({"kind": kind, "mid": mid, "env": body, "tick": tick, "secs": round(now - t0, 2), "verdict": yes, "by": getattr(c, "model", None)} | ({"answer": a} if isinstance(a, dict) and len(a) > 1 else {})) + "\n")
            self.log.flush()
            out.append((mid, kind, yes))
        self.pend = left
        return out

    def stats(self):
        if self.clock() - self.metered >= self.every:
            self.metered = self.clock()
            threading.Thread(target=self.s2.meter, daemon=True).start()
        s = np.array(self.secs[-500:]) if self.secs else np.zeros(1)
        return {f"luna_{k}": self.counts.get(k, 0) for k in ("asks", "fx_asks", "yes", "partly", "no", "none", "skip", "identify")} | {"luna_p50": round(float(np.median(s)), 2), "luna_p90": round(float(np.percentile(s, 90)), 2), "s2_weekly": self.s2.weekly} | ({"fx_p50": round(float(np.median(self.fxsecs[-200:])), 2)} if self.fxsecs else {})

    def close(self):
        self.s2.close()
        if self.sx is not None:
            self.sx.close()
        self.log.close()


class Verifier:
    def __init__(self, run, n, cap_per_hour=300, model="gpt-6-luna", before=30, after=30, frames=13, client=None, life_cap=200, life_flight=6, strong=None):
        self.run, self.n, self.cap, self.before, self.after, self.frames, self.life_cap = Path(run), n, cap_per_hour, before, after, frames, life_cap
        (self.run / "claims").mkdir(parents=True, exist_ok=True)
        make = client or (lambda ins, k, m=None: S2(model=m or model, effort="low", instructions=ins, workers=max(6, k), limit=k, timeout=120.0, log=str(self.run / "verify_s2.jsonl")))
        big = (lambda ins, k: make(ins, k, strong)) if strong else make
        self.clients = {"judge": make(PROMPT32, 4), "star": big(STAR, 4), "milestone": big(MILE, 2), "life": make(LIFE, life_flight)}
        self.meter0 = self.clients["judge"].weekly
        self.ring = [collections.deque(maxlen=3 * before + 2 * after + 30) for _ in range(n)]
        self.sparse = [collections.deque(maxlen=600) for _ in range(n)]
        self.due, self.out, self.stamps, self.lives, self.counts = [], [], collections.deque(), collections.deque(), collections.Counter()
        self.pool, self.life_pool, self.lock, self.cid = ThreadPoolExecutor(4), ThreadPoolExecutor(life_flight), threading.Lock(), 0
        self.log = open(self.run / "verify.jsonl", "a")

    def feed(self, tick, jpgs):
        for i, j in enumerate(jpgs):
            if j is not None:
                self.ring[i].append((tick, j))
                if not self.sparse[i] or tick - self.sparse[i][-1][0] >= 10:
                    self.sparse[i].append((tick, j))
        left = []
        for c in self.due:
            if tick < c["end"]:
                left.append(c)
            else:
                self.start(c)
        self.due = left

    def claim(self, i, tick, kind, intent, expect, fid=None):
        if kind not in KINDS:
            raise ValueError(kind)
        self.cid += 1
        b, r, e = (tick - 3 * self.before, tick - 2 * self.before, tick + 2 * self.after) if kind == "star" else (tick - self.before, tick, tick + self.after)
        self.due.append({"cid": self.cid, "env": int(i), "tick": int(tick), "kind": kind, "intent": intent, "expect": expect or "", "fid": None if fid is None else int(fid), "before": int(b), "ref": int(r), "end": int(e)})
        return self.cid

    def life(self, i, ticks, phrases):
        self.cid += 1
        ticks = [int(t) for t in ticks]
        ticks = [ticks[k] for k in np.linspace(0, len(ticks) - 1, 16).round().astype(int)] if len(ticks) > 16 else ticks
        c = {"cid": self.cid, "env": int(i), "tick": ticks[-1] if ticks else -1, "kind": "life", "intent": " | ".join(phrases), "expect": "", "fid": None, "phrases": list(phrases), "want": ticks}
        have = list(self.sparse[i]) + list(self.ring[i])
        pick = [min(have, key=lambda r: abs(r[0] - w)) for w in ticks] if have and phrases else []
        now = time.time()
        while self.lives and self.lives[0] < now - 3600:
            self.lives.popleft()
        with self.lock:
            self.counts["life_capped" if pick and len(self.lives) >= self.life_cap else "life_calls" if pick else "life_empty"] += 1
        if not pick:
            self.finish(c, "abstain", {"evidence": "no frames or phrases"})
        elif len(self.lives) >= self.life_cap:
            self.finish(c, "abstain", {"evidence": "hourly life cap"})
        else:
            self.lives.append(now)
            self.life_pool.submit(self.judge_life, c, pick)
        return self.cid

    def judge_life(self, c, pick):
        try:
            ticks, k = [t for t, _ in pick], len(c["phrases"])
            secs, t0 = [(t - ticks[0]) / 10 for t in ticks], time.time()
            path = self.run / "claims" / f"{c['cid']:06d}.jpg"
            sheet([cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_COLOR)[..., ::-1] for _, j in pick], secs, f"life {c['cid']} b{c['env']}", path, 4)
            try:
                ans = self.clients["life"].ask(life_text(c["phrases"], secs), [path], schema=life_schema(len(pick), k), effort="low", key=f"life:{c['cid']}", scale=1, timeout=120).result(130)
            except Exception as e:
                ans = {"error": f"{type(e).__name__} {str(e)[:120]}"}
            out, info = life_decide(ans, ticks, k)
            self.finish(c, out, info | {"ticks": ticks, "secs": round(time.time() - t0, 2), "sheet": str(path)}, ans, ticks, secs)
        except Exception as e:
            self.finish(c, "abstain", {"evidence": f"error {type(e).__name__} {str(e)[:120]}"})

    def start(self, c):
        ring = list(self.ring[c["env"]])
        pick = [min(ring, key=lambda r: abs(r[0] - w)) for w in [c["before"]] + list(np.linspace(c["ref"], c["end"], self.frames - 1))] if ring else []
        now = time.time()
        while self.stamps and self.stamps[0] < now - 3600:
            self.stamps.popleft()
        if not pick or pick[0][0] >= c["ref"]:
            return self.finish(c, "abstain", {"evidence": "no before frame"})
        if c["kind"] == "pound" and c["fid"] is None:
            return self.finish(c, "abstain", {"evidence": "no firing inside a window"})
        with self.lock:
            self.counts["capped" if len(self.stamps) >= self.cap else "calls"] += 1
        if len(self.stamps) >= self.cap:
            return self.finish(c, "abstain", {"evidence": "hourly cap"})
        self.stamps.append(now)
        self.pool.submit(self.judge, c, pick, [j for t, j in ring if c["ref"] <= t <= c["end"]] if c["kind"] == "star" else [])

    def judge(self, c, pick, span):
        try:
            ticks, secs = [t for t, _ in pick], [(t - c["ref"]) / 10 for t, _ in pick]
            ims, t0 = [cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_COLOR)[..., ::-1].copy() for _, j in pick], time.time()
            try:
                ans = self.clients[c["kind"] if c["kind"] in ("star", "milestone") else "judge"].ask(text(c["kind"], c["intent"], c["expect"], secs, (c["tick"] - c["ref"]) / 10), ims, schema=schema(len(ims), c["kind"]),
                                                                                   effort="low", key=f"verify:{c['cid']}", scale=2, timeout=120).result(130)
            except Exception as e:
                ans = {"error": f"{type(e).__name__} {str(e)[:120]}"}
            out, info = decide(c["kind"], ans, ticks, any(dark(j) for j in span) if c["kind"] == "star" else None)
            path = self.run / "claims" / f"{c['cid']:06d}.jpg"
            sheet(ims, secs, f"{c['cid']} b{c['env']} t{c['tick']} {c['kind']} {out}: {c['intent']}", path)
            self.finish(c, out, info | {"secs": round(time.time() - t0, 2), "sheet": str(path)}, ans, ticks, secs)
        except Exception as e:
            self.finish(c, "abstain", {"evidence": f"error {type(e).__name__} {str(e)[:120]}"})

    def finish(self, c, out, info, ans=None, ticks=None, secs=None):
        info = {"tick": c["tick"], "intent": c["intent"], "expect": c["expect"], "fid": c["fid"]} | info
        row = c | {"verdict": out, "info": info, "answer": ans, "ticks": ticks, "times": secs, "meter": self.clients["judge"].weekly, "time": round(time.time(), 2)}
        with self.lock:
            self.log.write(json.dumps(row) + "\n")
            self.log.flush()
            self.out.append((c["cid"], c["env"], c["kind"], out, info))
            self.counts[out] += 1

    def results(self):
        with self.lock:
            out, self.out = self.out, []
        return out

    def cost(self, refresh=False):
        c = self.clients["judge"]
        if refresh:
            c.meter()
        with self.lock:
            k = dict(self.counts)
        return {"calls": k.get("calls", 0), "capped": k.get("capped", 0), "achieved": k.get("achieved", 0), "failed": k.get("failed", 0), "abstain": k.get("abstain", 0), "waiting": len(self.due),
                "last_hour": len(self.stamps), "life_calls": k.get("life_calls", 0), "life_capped": k.get("life_capped", 0), "life_last_hour": len(self.lives), "meter0": self.meter0, "meter": c.weekly, "used": None if c.weekly is None or self.meter0 is None else c.weekly - self.meter0}

    def close(self):
        self.pool.shutdown(wait=True)
        self.life_pool.shutdown(wait=True)
        for c in self.clients.values():
            c.close()
        self.log.close()
