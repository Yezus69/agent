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
        "back on the route. state: one of ok, danger, dying, stuck. stick and buttons: the controller input a competent player would hold for the next second from "
        "exactly that frame to get on with the next objective; stick is the direction to push it as the controls of the brief define it (up = forward, away from the camera; "
        "none = centred; unknown = the frame does not show which way to go) and tilt how far: full, or half for slow, precise movement; buttons the buttons to press during that "
        "second (empty when none). Then events: moments where "
        "something was achieved or lost (frame index, what). Then next: what the player should do next from the last frame, one sentence.")
STICKS = ["none", "up", "up-right", "right", "down-right", "down", "down-left", "left", "up-left", "unknown"]
STATE = {"type": "string", "enum": ["ok", "danger", "dying", "stuck"]}
EVENT = {"type": "object", "properties": {"i": {"type": "integer"}, "what": {"type": "string"}}, "required": ["i", "what"], "additionalProperties": False}
BAND = 44
try:
    FONT = ImageFont.truetype("arial.ttf", 30)
except OSError:
    FONT = ImageFont.load_default(30)


def schema(buttons):
    frame = {"type": "object", "properties": {"i": {"type": "integer"}, "place": {"type": "string"}, "togo": {"type": "integer"}, "state": STATE, "stick": {"type": "string", "enum": STICKS}, "tilt": {"type": "string", "enum": ["full", "half"]},
                                              "buttons": {"type": "array", "items": {"type": "string", "enum": list(buttons)}}}, "required": ["i", "place", "togo", "state", "stick", "tilt", "buttons"], "additionalProperties": False}
    return {"type": "object", "properties": {"frames": {"type": "array", "items": frame}, "events": {"type": "array", "items": EVENT}, "next": {"type": "string"}}, "required": ["frames", "events", "next"], "additionalProperties": False}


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
    def __init__(self, s2, brief, n, buttons, span=120, d=768, shuffle=False, model="gpt-6.1-sol", effort="medium", flight=4, seed=0, ring=None):
        self.s2, self.brief, self.buttons, self.schema, self.span, self.shuffle, self.model, self.effort, self.flight = s2, brief, list(buttons), schema(buttons), span, shuffle, model, effort, flight
        self.rng, self.lock, self.rows, self.ready, self.pool = np.random.default_rng(seed), threading.Lock(), [[] for _ in range(n)], {}, ThreadPoolExecutor(flight)
        self.ring, self.near, self.closer = ring, [], 0
        self.calls = self.done = self.failed = self.skipped = self.flying = 0
        self.set = {"cls": torch.zeros(0, d, dtype=torch.half), "togo": torch.zeros(0), "stars": torch.zeros(0, dtype=torch.long), "pad": torch.zeros(0, 1 + len(buttons), dtype=torch.int8), "blocks": torch.zeros(0, 3, dtype=torch.long)}

    def offer(self, jpgs, cls, stars, tick, new):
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
                self.pool.submit(self.review, self.calls, i, rows, at)
                self.calls += 1
        if tick % 10 == 0:
            x = cls.detach().half().cpu()
            for i, row in enumerate(self.rows):
                row.append((jpgs[i], x[i], int(stars[i]), int(tick)))

    def review(self, call, env, rows, at=None):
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
            text = self.brief + "\n" + BODY.replace("N frames", f"{len(ticks)} frames")
            for attempt in range(2):
                a = self.s2.ask(text, pics, schema=self.schema, effort=self.effort, model=self.model, key={"call": call, "env": env, "attempt": attempt, "ticks": ticks}, scale=1).result()
                got = {f["i"]: f for f in (a or {}).get("frames", [])}
                if ticks and set(got) >= set(range(1, len(ticks) + 1)):
                    out, f = "done", [got[j + 1] for j in range(len(ticks))]
                    togo = [x["togo"] for x in f]
                    if at is None and self.ring is not None and len(self.set["togo"]) and min(togo) / 100 <= float(torch.quantile(self.set["togo"][-20000:], 0.1)):
                        with self.lock:
                            self.near = (self.near + [(env, stars[int(np.argmin(togo))], ticks[int(np.argmin(togo))])])[-8:]
                    return self.store(call, cls, togo, stars,
                                      [[-1 if x["stick"] == "unknown" else stick_cell(x["stick"], x["tilt"] == "half")] + [int(b in x["buttons"]) for b in self.buttons] for x in f])
        finally:
            with self.lock:
                setattr(self, out, getattr(self, out) + 1)
                self.flying -= 1
            self.s2.meter()

    def store(self, call, cls, togo, stars, pads):
        y, pads = torch.tensor(togo, dtype=torch.float32).clamp(min=0) / 100, torch.tensor(pads, dtype=torch.int8)
        with self.lock:
            p = torch.from_numpy(self.rng.permutation(len(y))) if self.shuffle else torch.arange(len(y))
            y, pads, s = y[p], pads[p], self.set
            self.set = {"cls": torch.cat([s["cls"], cls.half()]), "togo": torch.cat([s["togo"], y]), "stars": torch.cat([s["stars"], torch.tensor(stars, dtype=torch.long)]),
                        "pad": torch.cat([s["pad"], pads]), "blocks": torch.cat([s["blocks"], torch.tensor([[call, len(s["togo"]), len(y)]])])}

    def blocks(self, s, held=False):
        return s["blocks"][(s["blocks"][:, 0] % 10 == 0) == held]

    def count(self, held=False):
        return int(self.blocks(self.set, held)[:, 2].sum())

    def batch(self, k=128):
        s = self.set
        if not len(b := self.blocks(s)):
            return None
        b = b[torch.randint(len(b), (k,))]
        i, j = (b[:, 1] + (torch.rand(k) * b[:, 2]).long() for _ in range(2))
        return s["cls"][torch.cat([i, j])], s["togo"][torch.cat([i, j])], s["stars"][i] == s["stars"][j]

    def pads(self, k=256):
        s = self.set
        if not len(b := self.blocks(s)):
            return None
        b, rate = b[torch.randint(len(b), (k,))], s["pad"][:, 1:].float().mean(0).clamp(1e-6, 1 - 1e-6)
        i = b[:, 1] + (torch.rand(k) * b[:, 2]).long()
        return s["cls"][i], s["pad"][i], torch.stack([(0.5 / rate) ** 0.5, (0.5 / (1 - rate)) ** 0.5])

    @torch.no_grad()
    def accuracy(self, phi):
        s, dev, hit, total = self.set, next(phi.parameters()).device, 0, 0
        for _, a, m in self.blocks(s, True).tolist():
            p, y, st = phi(s["cls"][a:a + m].to(dev).float()).squeeze(-1).cpu(), s["togo"][a:a + m], s["stars"][a:a + m]
            ok = (st[:, None] == st) & (y[:, None] > y)
            hit, total = hit + int((ok & (p[:, None] > p)).sum()), total + int(ok.sum())
        return round(hit / total, 3) if total else None

    def stats(self, phi=None):
        return {"review_calls": self.calls, "review_done": self.done, "review_failed": self.failed, "review_skipped": self.skipped, "review_flying": self.flying, "review_closer": self.closer, "labels": self.count(),
                "val_labels": self.count(True), "val_pair_acc": self.accuracy(phi) if phi is not None else None, "s2_weekly": self.s2.weekly}

    def state(self):
        return dict(self.set) | {"calls": self.calls}

    def load(self, s):
        self.calls, self.set = int(s["calls"]), {k: s[k] for k in self.set}

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.s2.close()
