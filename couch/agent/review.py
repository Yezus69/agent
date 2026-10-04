import threading
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from couch.agent.novelty import jpeg

BODY = ("You are reviewing a recording of one play session of this game in order to coach the player, who is a beginner. Below are N frames from the session in time order; "
        "the band above each frame gives its index and the time since the session began. Use everything you know about this game. For every frame give: place (where the player "
        "is, a few words); progress, an integer 0-100: how close the player is at that moment to completing the next objective of the brief, judged as how much of the remaining "
        "route and work a competent player would still have from exactly there (0 = no better than a fresh start, or worse; 100 = objective completed). Two frames in the same area "
        "must differ when one is closer to the next step of the route than the other. A player who is off the route, in a dead end, falling, drowning or dying is lower than one at "
        "the same distance on the route. state: one of ok, danger, dying, stuck. Then events: moments where something was achieved or lost (frame index, what). Then next: what the "
        "player should do next from the last frame, one sentence.")
STATE = {"type": "string", "enum": ["ok", "danger", "dying", "stuck"]}
FRAME = {"type": "object", "properties": {"i": {"type": "integer"}, "place": {"type": "string"}, "progress": {"type": "integer"}, "state": STATE}, "required": ["i", "place", "progress", "state"], "additionalProperties": False}
EVENT = {"type": "object", "properties": {"i": {"type": "integer"}, "what": {"type": "string"}}, "required": ["i", "what"], "additionalProperties": False}
SCHEMA = {"type": "object", "properties": {"frames": {"type": "array", "items": FRAME}, "events": {"type": "array", "items": EVENT}, "next": {"type": "string"}}, "required": ["frames", "events", "next"], "additionalProperties": False}
BAND = 44
try:
    FONT = ImageFont.truetype("arial.ttf", 30)
except OSError:
    FONT = ImageFont.load_default(30)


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
    def __init__(self, s2, brief, n, d=768, shuffle=False, model="gpt-6.1-sol", effort="medium", flight=4, seed=0):
        self.s2, self.brief, self.shuffle, self.model, self.effort, self.flight, self.rng, self.lock = s2, brief, shuffle, model, effort, flight, np.random.default_rng(seed), threading.Lock()
        self.rows, self.pool, self.enc = [[] for _ in range(n)], ThreadPoolExecutor(flight), ThreadPoolExecutor(2)
        self.calls = self.done = self.failed = self.skipped = self.flying = 0
        self.set = {"cls": torch.zeros(0, d, dtype=torch.half), "y": torch.zeros(0), "stars": torch.zeros(0, dtype=torch.long), "blocks": torch.zeros(0, 3, dtype=torch.long)}

    def offer(self, frames, cls, stars, tick, new):
        ends = [i for i in np.flatnonzero(new) if self.rows[i]]
        if ends:
            with self.lock:
                go = sorted(self.rng.permutation(ends)[:max(self.flight - self.flying, 0)])
                self.flying, self.skipped = self.flying + len(go), self.skipped + len(ends) - len(go)
            for i in go:
                self.pool.submit(self.review, self.calls, int(i), self.rows[i])
                self.calls += 1
        for i in np.flatnonzero(new):
            self.rows[i] = []
        if tick % 10 == 0:
            x = cls.detach().half().cpu()
            for i, row in enumerate(self.rows):
                row.append((self.enc.submit(jpeg, frames[i].copy()), x[i], int(stars[i]), int(tick)))

    def review(self, call, env, rows):
        out = "failed"
        try:
            keep = keyed(torch.stack([r[1] for r in rows]).float().numpy())
            if len(keep) < 12:
                out = "skipped"
                return
            frames = [cv2.imdecode(np.frombuffer(rows[k][0].result(), np.uint8), cv2.IMREAD_COLOR)[..., ::-1] for k in keep]
            pics, text = sheets(frames, [f"#{j + 1}  {k // 60:02d}:{k % 60:02d}" for j, k in enumerate(keep)]), self.brief + "\n" + BODY.replace("N frames", f"{len(keep)} frames")
            for attempt in range(2):
                key = {"call": call, "env": env, "attempt": attempt, "ticks": [rows[k][3] for k in keep]}
                a = self.s2.ask(text, pics, schema=SCHEMA, effort=self.effort, model=self.model, key=key, scale=1).result()
                got = {f.get("i"): f.get("progress") for f in (a or {}).get("frames", []) if isinstance(f, dict) and isinstance(f.get("progress"), (int, float))}
                if set(got) >= set(range(1, len(keep) + 1)):
                    out = "done"
                    return self.store(call, torch.stack([rows[k][1] for k in keep]), [got[j + 1] for j in range(len(keep))], [rows[k][2] for k in keep])
        finally:
            with self.lock:
                setattr(self, out, getattr(self, out) + 1)
                self.flying -= 1
            self.s2.meter()

    def store(self, call, cls, y, stars):
        y = torch.tensor(y, dtype=torch.float32).clamp(0, 100) / 100
        with self.lock:
            y, s = y[torch.from_numpy(self.rng.permutation(len(y)))] if self.shuffle else y, self.set
            self.set = {"cls": torch.cat([s["cls"], cls.half()]), "y": torch.cat([s["y"], y]), "stars": torch.cat([s["stars"], torch.tensor(stars, dtype=torch.long)]),
                        "blocks": torch.cat([s["blocks"], torch.tensor([[call, len(s["y"]), len(y)]])])}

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
        return s["cls"][torch.cat([i, j])], s["y"][torch.cat([i, j])], (s["stars"][i] == s["stars"][j]) & (s["y"][i] != s["y"][j])

    @torch.no_grad()
    def accuracy(self, phi):
        s, dev, hit, total = self.set, next(phi.parameters()).device, 0, 0
        for _, a, m in self.blocks(s, True).tolist():
            p, y, st = phi(s["cls"][a:a + m].to(dev).float()).squeeze(-1).cpu(), s["y"][a:a + m], s["stars"][a:a + m]
            ok = (st[:, None] == st) & (y[:, None] > y)
            hit, total = hit + int((ok & (p[:, None] > p)).sum()), total + int(ok.sum())
        return round(hit / total, 3) if total else None

    def stats(self, phi=None):
        return {"review_calls": self.calls, "review_done": self.done, "review_failed": self.failed, "review_skipped": self.skipped, "review_flying": self.flying, "labels": self.count(),
                "val_labels": self.count(True), "val_pair_acc": self.accuracy(phi) if phi is not None else None, "s2_weekly": self.s2.weekly}

    def state(self):
        return dict(self.set) | {"calls": self.calls}

    def load(self, s):
        self.calls, self.set = int(s["calls"]), {k: s[k] for k in self.set}

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.s2.close()
