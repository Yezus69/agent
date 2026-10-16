import collections
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from couch.adapter.base import stick_cell

BODY = ("You are reviewing a recording of one play session of this game in order to coach the player, who is a beginner. Below are N frames from the session in time order; "
        "the band above each frame gives its index and the time since the session began. Use everything you know about this game. For every frame give: place (where the player "
        "is, a few words); togo, an integer: the seconds of play a competent player would still need from exactly that frame to complete the next objective of the brief "
        "(0 = objective completed). A player who is off the route, held in a menu or a message, in a dead end, falling, drowning or dying needs the extra seconds it takes to get "
        "back on the route. credit, an integer: the seconds by which the player's own actions between the previous frame and this one brought the objective closer, that is how much the "
        "seconds a competent player would still need fell because of what the player did; negative when ground was lost (the player fell, died, was knocked back, wandered off or "
        "lost what they held), 0 when nothing changed or it cannot be told, and 0 for the first frame; every achievement or loss listed under events must show in the credit of its "
        "frame. state: one of ok, danger, dying, stuck. stick and buttons: the controller input a competent player would hold for the next second from "
        "exactly that frame to get on with the next objective; stick is the direction to push it as the controls of the brief define it (up = forward, away from the camera; "
        "none = centred; unknown = the frame does not show which way to go) and tilt how far: full, or half for slow, precise movement; buttons the buttons to press during that "
        "second (empty when none). Then events: moments where "
        "something was achieved or lost (frame index, what). Then next: what the player should do next from the last frame, one sentence. Then goal: the single next step this "
        "player should take from the last frame to get on with the objective, an imperative phrase of at most 8 words that names the place or object (for example \"cross the wooden "
        "bridge\", \"ride the checkerboard lift up\", \"climb onto the Chain Chomp's post\", \"ground pound the post\"). Then segments: the frames split into consecutive stretches "
        "(from and to are frame indices; the first starts at frame 1, each starts at the frame after the previous one ended, the last ends at the last frame), each with did: what "
        "the player actually accomplished in that stretch, in the same imperative style, whether or not it helped (for example \"fall into the trench\", \"wander on the grass\", "
        "\"cross the wooden bridge\", \"pause the game\"). Then told: one entry for each step listed under TOLD below, which the player was told to do during "
        "the listed frames, with from and to as listed and done: the index of the first frame that shows the step accomplished, or 0 if it was not accomplished within those "
        "frames; judge only what the frames show (an empty list when nothing is listed).")
HEAD = "COACH'S NOTE (your own, from earlier recordings of this player; follow its objective): "
ASK = ("You are the coach of this player. Each recording you review is at most two minutes long and you never see more than one, so this digest of your own earlier reviews is your only "
       "memory. Write the coach's note that will be shown to you at the top of every future review: what the player can already do reliably, where exactly they are stuck and for how "
       "long, which objective they should pursue next and why (stay with the current one or switch to another that suits what this player can and cannot do), and the two or three most "
       "important tactical instructions for it. At most 130 words, plain sentences. The player learns by practising for hours under one objective and a switch restarts that practice: "
       "judge an objective by the trend of your estimates over the hours under it, and change it only when that trend shows it is not working for this player, or it was completed. objective: its name in a few words. switch: true only when this objective differs from the one of the previous "
       "note or, when there is none, from the one your reviews have been steering to.")
NOTE = {"type": "object", "properties": {"note": {"type": "string"}, "objective": {"type": "string"}, "switch": {"type": "boolean"}}, "required": ["note", "objective", "switch"], "additionalProperties": False}
STICKS = ["none", "up", "up-right", "right", "down-right", "down", "down-left", "left", "up-left", "unknown"]
STATE = {"type": "string", "enum": ["ok", "danger", "dying", "stuck"]}
EVENT = {"type": "object", "properties": {"i": {"type": "integer"}, "what": {"type": "string"}}, "required": ["i", "what"], "additionalProperties": False}
TOLD = {"type": "object", "properties": {"from": {"type": "integer"}, "to": {"type": "integer"}, "done": {"type": "integer"}}, "required": ["from", "to", "done"], "additionalProperties": False}
SEGMENT = {"type": "object", "properties": {"from": {"type": "integer"}, "to": {"type": "integer"}, "did": {"type": "string"}}, "required": ["from", "to", "did"], "additionalProperties": False}
BAND = 44
try:
    FONT = ImageFont.truetype("arial.ttf", 30)
except OSError:
    FONT = ImageFont.load_default(30)


def pointed(buttons):
    p = json.loads(json.dumps(POINTED))
    p["properties"]["press"] = {"type": "string", "enum": ["none", *buttons]}
    p["required"].append("press")
    return p


def schema(buttons):
    frame = {"type": "object", "properties": {"i": {"type": "integer"}, "place": {"type": "string"}, "togo": {"type": "integer"}, "credit": {"type": "integer"}, "state": STATE, "stick": {"type": "string", "enum": STICKS}, "tilt": {"type": "string", "enum": ["full", "half"]},
                                              "buttons": {"type": "array", "items": {"type": "string", "enum": list(buttons)}}}, "required": ["i", "place", "togo", "credit", "state", "stick", "tilt", "buttons"], "additionalProperties": False}
    return {"type": "object", "properties": {"frames": {"type": "array", "items": frame}, "events": {"type": "array", "items": EVENT}, "next": {"type": "string"}, "goal": {"type": "string"},
                                             "segments": {"type": "array", "items": SEGMENT}, "told": {"type": "array", "items": TOLD}},
            "required": ["frames", "events", "next", "goal", "segments", "told"], "additionalProperties": False}


def runs(m):
    out = []
    for r in m:
        if not out or r[5] != out[-1][0]:
            out.append([r[5], r[0], r[0], []])
        out[-1][2], out[-1][3] = r[0], out[-1][3] + list(r[2])
    return out


def keyed(c, lo=40, hi=48):
    c, a, b, best = c / np.linalg.norm(c, axis=1, keepdims=True), 0.0, 1.0, []
    for _ in range(40):
        m, keep = (a + b) / 2, [0]
        for k in range(1, len(c)):
            if k - keep[-1] >= 2 and 1 - c[k] @ c[keep[-1]] > m:
                keep.append(k)
        if lo <= len(keep) <= hi:
            return keep
        best = keep if len(best) < len(keep) <= hi else best
        a, b = (m, b) if len(keep) > hi else (a, m)
    return best


def stretches(cmds):
    out = []
    for j, c in enumerate(cmds):
        if out and out[-1][2] == c and out[-1][1] == j:
            out[-1][1] = j + 1
        elif c >= 0:
            out.append([j + 1, j + 1, c])
    return [(p, q, min(q + 1, len(cmds)), c) for p, q, c in out]


def prompt(brief, note, n, told):
    return (brief + "\n" + (HEAD + note + "\n" if note else "") + BODY.replace("N frames", f"{n} frames") + "\nTOLD:"
            + ("".join(f'\n- frames {p}-{q}: "{t}"' for p, q, t in told) or " nothing."))


def sheets(frames, labels):
    out = []
    for s in range(0, len(frames), 12):
        sheet = Image.new("RGB", (4 * 640, (min(12, len(frames) - s) + 3) // 4 * (480 + BAND)), (255, 255, 255))
        for j in range(s, min(s + 12, len(frames))):
            x, y = (j - s) % 4 * 640, (j - s) // 4 * (480 + BAND)
            sheet.paste((20, 20, 20), (x, y, x + 640, y + BAND))
            ImageDraw.Draw(sheet).text((x + 10, y + 5), labels[j], fill=(255, 255, 0), font=FONT)
            sheet.paste(Image.fromarray(frames[j]).resize((640, 480), Image.NEAREST), (x, y + BAND))
        out.append(np.asarray(sheet))
    return out


class Review:
    def __init__(self, s2, brief, n, buttons, span=120, d=768, shuffle=False, model="gpt-6.1-sol", effort="medium", flight=4, seed=0, ring=None, every=3600.0, words=None, archive=None):
        self.s2, self.brief, self.buttons, self.schema, self.span, self.shuffle, self.model, self.effort, self.flight = s2, brief, list(buttons), schema(buttons), span, shuffle, model, effort, flight
        self.rng, self.lock, self.rows, self.ready, self.pool = np.random.default_rng(seed), threading.Lock(), [[] for _ in range(n)], {}, ThreadPoolExecutor(flight)
        self.ring, self.near, self.closer, self.every, self.memo, self.coaching = ring, [], 0, every, [], False
        self.words, self.command, self.commanded, self.archive = words, np.full(n, -1), np.full(n, -1), archive
        self.since, self.note, self.objective, self.noted, self.at, self.notes = 0, "", "", 0.0, 0, []
        self.calls = self.done = self.failed = self.skipped = self.flying = self.judged = self.met = 0
        self.set = {"cls": torch.zeros(0, d, dtype=torch.half), "togo": torch.zeros(0), "stars": torch.zeros(0, dtype=torch.long), "pad": torch.zeros(0, 1 + len(buttons), dtype=torch.int8), "blocks": torch.zeros(0, 3, dtype=torch.long)}

    def offer(self, jpgs, cls, stars, tick, new, seconds):
        for i, row in enumerate(self.rows):
            if row and (new[i] or len(row) >= self.span):
                self.skipped, self.ready[i], self.rows[i] = self.skipped + (i in self.ready), row, []
        if self.ready or self.near:
            with self.lock:
                free = max(self.flight - self.flying, 0)
                near, self.near = self.near[::-1][:(free + 1) // 2], self.near[:-((free + 1) // 2) or len(self.near)]
                go = sorted(self.rng.permutation(list(self.ready))[:free - len(near)].tolist())
                self.flying, self.closer = self.flying + len(go) + len(near), self.closer + len(near)
            for i, rows, at in [(i, self.ready.pop(i), None) for i in go] + near:
                self.pool.submit(self.review, self.calls, i, rows, at, seconds)
                self.calls += 1
        if tick % 10 == 0:
            x = cls.detach().half().cpu()
            for i, row in enumerate(self.rows):
                row.append((jpgs[i], x[i], int(stars[i]), int(tick)))

    def coach(self, seconds, stars):
        with self.lock:
            m = self.memo = [r for r in self.memo if r[0] > seconds - 10800]
            if self.coaching or len(m) < 20 or self.note and seconds - self.noted < self.every and stars == self.at:
                return
            places, events, nexts = collections.defaultdict(list), [e for r in m for e in r[3]], [r[4] for r in m]
            for r in m:
                for p, t in zip(r[1], r[2]):
                    places[p].append(t)
            text = "\n".join([self.brief, f"The player has now played {seconds / 3600:.1f} hours ({len(m)} reviewed recordings in the last 3 hours across {len(self.rows)} parallel sessions of the "
                              f"same player). Objectives completed so far (the brief's counter, summed over the sessions): {stars}.",
                              f"Your previous coach's note, written {round((seconds - self.noted) / 60)} minutes ago, named the objective \"{self.objective}\": {self.note}" if self.note else "There is no previous coach's note.",
                              "The objective each of your notes named (hours of play when it was written): " + "; ".join(f"{t / 3600:.1f} h \"{o}\"" for t, o in self.notes),
                              "The objectives in force over the last 3 hours, with the hours of play reviewed under each and your estimates then (median, lowest tenth, lowest):"]
                             + [f"- \"{o}\" from {a / 3600:.1f} h to {z / 3600:.1f} h: {int(np.median(t))} s, {int(np.percentile(t, 10))} s, {min(t)} s" for o, a, z, t in runs(m)] + [
                              "Your own estimates of the seconds a competent player would still need, over all reviewed frames, hour by hour:"]
                             + [f"hours {(seconds - 3600 * (k + 1)) / 3600:.1f} to {(seconds - 3600 * k) / 3600:.1f}: median {int(np.median(t))} s, lowest tenth {int(np.percentile(t, 10))} s, lowest {min(t)} s"
                                for k in (2, 1, 0) if (t := [x for r in m if seconds - 3600 * (k + 1) < r[0] <= seconds - 3600 * k for x in r[2]])]
                             + ["Where the player was in the last 3 hours (your place labels, number of frames, median seconds still needed):"]
                             + [f"- {p}: {len(t)} frames, {int(np.median(t))} s" for p, t in sorted(places.items(), key=lambda kv: -len(kv[1]))[:30]]
                             + ["Most frequent kinds of events you reported in the last 3 hours:"] + [f"- {k} ...: {c}" for k, c in collections.Counter(" ".join(e.lower().split()[:4]) for e in events).most_common(14)]
                             + ["A random sample of the events you reported in the last 3 hours:"] + ["- " + events[i] for i in self.rng.permutation(len(events))[:40]]
                             + ["Your advice at the end of five recent recordings:"] + ["- " + nexts[i] for i in self.rng.permutation(len(nexts))[:5]] + [ASK])
            self.coaching = True
            self.pool.submit(self.advise, text, seconds, stars)

    def advise(self, text, seconds, stars):
        try:
            a = self.s2.ask(text, [], schema=NOTE, effort="high", model=self.model, key={"coach": round(seconds), "stars": stars}).result()
            with self.lock:
                if a:
                    self.note, self.objective, self.noted, self.at = a["note"], a["objective"], seconds, stars
                    self.notes.append((seconds, a["objective"]))
                    if a["switch"]:
                        self.since, self.near = len(self.set["togo"]), []
        finally:
            self.coaching = False

    def review(self, call, env, rows, at, seconds):
        out = "failed"
        try:
            if at is None:
                keep = keyed(torch.stack([r[1] for r in rows]).float().numpy())
                ticks, cls, stars = [rows[k][3] for k in keep], torch.stack([rows[k][1] for k in keep]), [rows[k][2] for k in keep]
                frames = [cv2.imdecode(np.frombuffer(rows[k][0], np.uint8), cv2.IMREAD_COLOR)[..., ::-1] for k in keep]
            else:
                ticks, frames, cls = self.ring.span(env, at - 60, at + 60, 3)
                stars = [rows] * len(ticks)
            pics = sheets(frames, [f"#{j + 1}  {(t - ticks[0]) // 600:02d}:{(t - ticks[0]) % 600 / 10:04.1f}" for j, t in enumerate(ticks)])
            told = [x for x in stretches(self.ring.shown(env, ticks)) if x[3] < len(self.words.texts)] if self.ring is not None and self.words is not None else []
            text = prompt(self.brief, self.note, len(ticks), [(p, q, self.words.texts[c]) for p, _, q, c in told])
            epoch, objective = self.since, self.objective
            for attempt in range(2):
                a = self.s2.ask(text, pics, schema=self.schema, effort=self.effort, model=self.model, key={"call": call, "env": env, "attempt": attempt, "ticks": ticks}, scale=1).result()
                got = {f["i"]: f for f in (a or {}).get("frames", [])}
                if ticks and set(got) >= set(range(1, len(ticks) + 1)):
                    out, f = "done", [got[j + 1] for j in range(len(ticks))]
                    if self.archive is not None:
                        jp = [cv2.imencode(".jpg", np.ascontiguousarray(x[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes() for x in frames]
                        np.savez(self.archive / f"{call:07d}.npz", env=env, ticks=np.array(ticks), jpg=np.frombuffer(b"".join(jp), np.uint8), off=np.cumsum([0] + [len(x) for x in jp]),
                                 answer=np.array(json.dumps(a)), note=np.array(self.note), told=np.array(json.dumps([[p, q, self.words.texts[c]] for p, _, q, c in told])))
                    togo, credit = [x["togo"] for x in f], [x["credit"] / 100 for x in f]
                    ids = self.words.ids([a["goal"]] + [x["did"] for x in a["segments"]]) if self.words is not None else None
                    with self.lock:
                        self.memo.append((seconds, [x["place"] for x in f], togo, [e["what"] for e in a["events"]], a["next"], objective))
                        if self.ring is not None and epoch == self.since:
                            self.ring.credit(env, ticks, credit[:1] + self.rng.permutation(credit[1:]).tolist() if self.shuffle else credit, at is not None)
                            if ids is not None:
                                self.label(env, ticks, a["segments"], ids, at)
                            self.judge(env, ticks, told, a.get("told", []), at)
                            if at is None and len(t := self.set["togo"][max(self.since, len(self.set["togo"]) - 20000):]) and min(togo) / 100 <= float(torch.quantile(t, 0.1)):
                                self.near = (self.near + [(env, stars[int(np.argmin(togo))], ticks[int(np.argmin(togo))])])[-8:]
                        if ids is not None and at is None and ticks[-1] > self.commanded[env]:
                            self.command[env], self.commanded[env] = ids[0], ticks[-1]
                    return self.store(call, cls, togo, stars,
                                      [[-1 if x["stick"] == "unknown" else stick_cell(x["stick"], x["tilt"] == "half")] + [int(b in x["buttons"]) for b in self.buttons] for x in f], epoch)
        finally:
            with self.lock:
                setattr(self, out, getattr(self, out) + 1)
                self.flying -= 1
            self.s2.meter()

    def label(self, env, ticks, segments, ids, at):
        ok = [(s["from"], s["to"], g) for s, g in zip(segments, ids[1:]) if 1 <= s["from"] <= s["to"] <= len(ticks)]
        g = [x[2] for x in ok]
        for (a, z, _), x in zip(ok, self.rng.permutation(g).tolist() if self.shuffle else g):
            self.ring.segment(env, ticks[a - 1], ticks[z] - 1 if z < len(ticks) else ticks[-1] + (10 if at is None else 3) - 1, x)

    def judge(self, env, ticks, told, said, at):
        got = {(x["from"], x["to"]): x["done"] for x in said}
        done = [d if (d := got.get((p, q))) is not None and (d == 0 or p <= d <= q) else None for p, _, q, _ in told]
        if self.shuffle:
            k, old = [j for j, d in enumerate(done) if d is not None], list(done)
            for j, i in zip(k, self.rng.permutation(k).tolist()):
                p, _, q, _ = told[j]
                done[j] = old[i] if not old[i] or p <= old[i] <= q else int(self.rng.integers(p, q + 1))
        for (p, last, _, c), d in reversed(list(zip(told, done))):
            if d is not None:
                self.ring.judge(env, ticks[p - 2] + 1 if p > 1 else ticks[0], ticks[last] - 1 if last < len(ticks) else ticks[-1] + (10 if at is None else 3) - 1, c, ticks[d - 1] if d else None)
                self.judged, self.met = self.judged + 1, self.met + bool(d)

    def store(self, call, cls, togo, stars, pads, epoch=None):
        y, pads = torch.tensor(togo, dtype=torch.float32).clamp(min=0) / 100, torch.tensor(pads, dtype=torch.int8)
        with self.lock:
            if epoch not in (None, self.since):
                return
            p = torch.from_numpy(self.rng.permutation(len(y))) if self.shuffle else torch.arange(len(y))
            y, pads, s = y[p], pads[p], self.set
            self.set = {"cls": torch.cat([s["cls"], cls.half()]), "togo": torch.cat([s["togo"], y]), "stars": torch.cat([s["stars"], torch.tensor(stars, dtype=torch.long)]),
                        "pad": torch.cat([s["pad"], pads]), "blocks": torch.cat([s["blocks"], torch.tensor([[call, len(s["togo"]), len(y)]])])}

    def blocks(self, s, held=False):
        return s["blocks"][((s["blocks"][:, 0] % 10 == 0) == held) & (s["blocks"][:, 1] >= self.since)]

    def count(self, held=False):
        return int(self.blocks(self.set, held)[:, 2].sum())

    def pads(self, k=256):
        s = self.set
        if not len(b := self.blocks(s)):
            return None
        b, rate = b[torch.randint(len(b), (k,))], s["pad"][:, 1:].float().mean(0).clamp(1e-6, 1 - 1e-6)
        i = b[:, 1] + (torch.rand(k) * b[:, 2]).long()
        return s["cls"][i], s["pad"][i], torch.stack([(0.5 / rate) ** 0.5, (0.5 / (1 - rate)) ** 0.5])

    def stats(self):
        return {"review_calls": self.calls, "review_done": self.done, "review_failed": self.failed, "review_skipped": self.skipped, "review_flying": self.flying, "review_closer": self.closer,
                "labels": len(self.set["togo"]), "epoch_labels": self.count(), "val_labels": self.count(True), "objective": self.objective, "s2_weekly": self.s2.weekly,
                "goals": len(self.words.texts) if self.words is not None else 0, "commands": int((self.command >= 0).sum()),
                "told_ranges": self.judged, "told_done": self.met}

    def state(self):
        return dict(self.set) | {"calls": self.calls, "since": self.since, "note": self.note, "objective": self.objective, "noted": self.noted, "at": self.at, "memo": self.memo, "notes": self.notes,
                              "words": self.words.state() if self.words is not None else {"texts": []}, "command": self.command.tolist()}

    def load(self, s):
        self.calls, self.set = int(s["calls"]), {k: s[k] for k in self.set}
        self.since, self.note, self.objective, self.noted, self.at, self.notes = s.get("since", 0), s.get("note", ""), s.get("objective", ""), s.get("noted", 0.0), s.get("at", 0), s.get("notes", [])
        self.memo = [tuple(r) + ("",) * (6 - len(r)) for r in s.get("memo", [])]
        if self.words is not None:
            self.words.load(s.get("words", {"texts": []}))
        k = min(len(c := s.get("command", [])), len(self.command))
        self.command[:k] = c[:k]
        if (gid := int(self.command.max())) >= (vocab := len(self.words.texts) if self.words is not None else 0):
            raise ValueError(f"Checkpoint command phrase ID {gid} exceeds loaded vocabulary ({vocab} phrases); restore words.pt")

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.s2.close()


POINT = ("You are shown 4 frames of the game in time order: 15 s ago, 10 s ago, 5 s ago and NOW (the last image); each is the screen upscaled 2x. Use the earlier frames "
         "to work out where the player is and where they came from. Mark ONE point on the LAST image: the place the character the player controls should go next on the way "
         "to the current objective (in first person the character is the camera). A controller will steer there and ask you again in 10-30 seconds, so mark the next useful "
         "place on the way (a door, a path, a bridge, a slope, an object, an opponent), not the final goal if it is out of sight or out of reach. Give the point in pixels of "
         "the ORIGINAL frame (half of the position in the image you see): origin top left, x to the right, y down. If the next place is not on screen, give a point on the "
         "screen edge in its direction and set reach to offscreen. Answer JSON: where (where the player is now, a few words), target (a short phrase naming the place), "
         "x, y, reach (walk: walk or run there; jump: needs a jump; offscreen: not visible), edge (the screen edge toward it if offscreen, else none), "
         "press (one controller button the controller should press when it gets there, as the brief's controls name them, for example to jump in, attack or act on the "
         "target; none when it only needs to get there).")
POINTED = {"type": "object", "properties": {"where": {"type": "string"}, "target": {"type": "string"}, "x": {"type": "integer"}, "y": {"type": "integer"},
                                            "reach": {"type": "string", "enum": ["walk", "jump", "offscreen"]}, "edge": {"type": "string", "enum": ["none", "left", "right", "top", "bottom"]}},
           "required": ["where", "target", "x", "y", "reach", "edge"], "additionalProperties": False}


class Pointer:
    def __init__(self, s2, brief, objective, n, buttons, hw=(240, 320), every=120, gap=30, effort="medium", memory=8, hz=10.0):
        self.s2, self.text, self.n, self.hw, self.every, self.gap, self.effort, self.hz = s2, f"{brief}\nCURRENT OBJECTIVE: {objective}\n\n{POINT}", n, hw, every, gap, effort, hz
        self.ring, self.fut, self.asked, self.answers = [collections.deque(maxlen=151) for _ in range(n)], [None] * n, np.full(n, -10 ** 9), []
        self.memory, self.schema, self.buttons = [collections.deque(maxlen=memory) for _ in range(n)], pointed(buttons), list(buttons)

    def offer(self, jpgs):
        for i, j in enumerate(jpgs):
            self.ring[i].append(j)

    def ask(self, i, t):
        r = self.ring[i]
        if len(r) < 151 or self.fut[i] is not None:
            return
        frames = [cv2.imdecode(np.frombuffer(r[j], np.uint8), cv2.IMREAD_COLOR)[..., ::-1] for j in (0, 50, 100, 150)]
        text = self.text
        if self.memory[i]:
            text += "\n\nYOUR EARLIER ANSWERS IN THIS SESSION, oldest first (where the player was when you answered, and what you sent them to). Use them: if a place you sent them to did not lead on, try something else.\n" + "\n".join(
                f"- {round((t - u) / self.hz)} s ago: at {w}; sent to {g} ({r})" for u, w, g, r in self.memory[i])
        self.fut[i], self.asked[i] = (t, self.s2.ask(text, frames, schema=self.schema, effort=self.effort, key=f"point:{i}:{t}", scale=2)), t

    def drop(self, i):
        self.fut[i] = None
        self.ring[i].clear()

    def __call__(self, t, idle, free=None):
        out = [None] * self.n
        for i in range(self.n):
            if self.fut[i] is not None and self.fut[i][1].done():
                t0, f = self.fut[i]
                self.fut[i] = None
                try:
                    a = f.result()
                except Exception:
                    a = None
                a = a if isinstance(a, dict) else None
                self.answers.append({"env": i, "asked": int(t0), "t": int(t), "answer": a})
                if a:
                    self.memory[i].append((t0, a.get("where", ""), a.get("target", ""), a.get("reach", "") + ("" if a.get("press", "none") == "none" else f", press {a.get('press')}")))
                if a and isinstance(a.get("x"), int) and isinstance(a.get("y"), int):
                    out[i] = ("edge", a.get("edge", "top")) if a.get("reach") == "offscreen" else ("goal", min(self.hw[1] - 1, max(0, a["x"])), min(self.hw[0] - 1, max(0, a["y"])), a.get("reach"), self.buttons.index(a["press"]) if a.get("press") in self.buttons else -1)
            if out[i] is None and (free is None or free[i]) and (t - self.asked[i] >= self.every or (idle[i] and t - self.asked[i] >= self.gap)):
                self.ask(i, t)
        return out
