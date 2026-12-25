"""Reading what stands on the screen: objectives, button hints, speech boxes, signs. A small open text reader (PP-OCRv6) finds the lines of writing and says what they are.
So a game never seen before can say in words what it wants, and the player understands it as it understands the booklet."""
import json
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from yard.player import LONG, SIGNS, WORDS
from yard.words import words_of

MODELS, NET = Path.home() / "models/pp-ocrv6", Path.home() / "models/embeddinggemma-2"
WIDE = 320  # a line is read at 48 x 320; longer ones are pressed together a little


class Reader:
    def __init__(self, dev, dtype=torch.float16):
        from transformers import PPOCRV6SmallDetForObjectDetection, PPOCRV6SmallRecForTextRecognition

        self.dev, self.type = torch.device(dev), dtype
        self.find = PPOCRV6SmallDetForObjectDetection.from_pretrained(MODELS / "small_det").to(dev, dtype).eval()
        self.say = PPOCRV6SmallRecForTextRecognition.from_pretrained(MODELS / "small_rec").to(dev, dtype).eval()
        self.letters = json.load(open(MODELS / "small_rec/preprocessor_config.json"))["character_list"]
        c = lambda *x: torch.tensor(x, device=dev, dtype=dtype).view(1, 3, 1, 1)
        self.mean, self.std = c(0.406, 0.456, 0.485), c(0.225, 0.224, 0.229)

    @torch.inference_mode()
    def __call__(self, rgb, lines=12, sure=0.6):
        """rgb (n, 480, 640, 3) uint8 -> for each picture up to `lines` of (text, (x, y, w, h) as shares of the picture), from top to bottom"""
        x = torch.as_tensor(rgb).to(self.dev).permute(0, 3, 1, 2).flip(1).to(self.type) / 255  # blue first, as these nets have learned it
        if x.shape[-1] < 640:  # small letters are easier to read when they are bigger
            x = F.interpolate(x.float(), size=(480, 640), mode="bicubic").clamp(0, 1).to(self.type)
        where = (self.find(pixel_values=(x - self.mean) / self.std).last_hidden_state[:, 0] > 0.3).to(torch.uint8).cpu().numpy()
        H, W = x.shape[-2:]
        boxes = []
        for i, m in enumerate(where):
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST) if m.shape != (H, W) else m
            _, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            for a, b, w, h, area in sorted(stats[1:].tolist(), key=lambda s: -s[4])[:lines]:
                if w < 8 or h < 5 or area < 0.4 * w * h:
                    continue
                grow = 0.75 * h  # the net marks only the heart of a line
                boxes.append((i, max(0, a - grow), max(0, b - grow), min(W, a + w + grow), min(H, b + h + grow)))
        out = [[] for _ in where]
        if not boxes:
            return out
        b = torch.tensor(boxes, dtype=torch.float32, device=self.dev)
        size = b[:, 3:] - b[:, 1:3]
        full = (size[:, 0] / size[:, 1] * 48).clamp(max=WIDE)  # how much of the strip the line fills
        u = (torch.arange(WIDE, device=self.dev) + 0.5)[None] / full[:, None]
        v = (torch.arange(48, device=self.dev) + 0.5) / 48
        g = torch.stack([(b[:, 1, None] + u * size[:, :1]) / W * 2 - 1, torch.zeros_like(u)], -1)[:, None].repeat(1, 48, 1, 1)
        g[..., 1] = ((b[:, 2, None] + v[None] * size[:, 1:]) / H * 2 - 1)[..., None]
        strip = torch.cat([F.grid_sample(x[i : i + 1].float().expand(int((b[:, 0] == i).sum()), -1, -1, -1), g[b[:, 0] == i], mode="bilinear", align_corners=False) for i in range(len(x)) if (b[:, 0] == i).any()])
        strip = torch.where((u <= 1)[:, None, None], strip * 2 - 1, 0.0).to(self.type)
        p = self.say(pixel_values=strip).last_hidden_state.float()
        like, k = p.max(-1)
        new = torch.cat([torch.ones_like(k[:, :1], dtype=torch.bool), k[:, 1:] != k[:, :-1]], 1) & (k != 0)
        score = ((like * new).sum(1) / new.sum(1).clamp_min(1)).cpu().numpy()
        k, new = k.cpu().numpy(), new.cpu().numpy()
        for (i, x0, y0, x1, y1), q, on, s in zip(boxes, k, new, score):
            text = "".join(self.letters[j] if j < len(self.letters) else " " for j in q[on]).strip()
            if s > sure and any(c.isalnum() for c in text):
                out[i].append((text, (x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H)))
        return [sorted(o, key=lambda l: l[1][1]) for o in out]


class Signs:
    """Reads while the game goes on: look() begins, got() has the pages when they are done. A page: its words as numbers, as the booklet's are, and where on the screen each stands."""

    def __init__(self, dev, room=4000):
        from transformers import AutoModel, AutoTokenizer

        self.reader, self.dev, self.room, self.known = Reader(dev), torch.device(dev), room, OrderedDict()
        self.cut, self.net = AutoTokenizer.from_pretrained(NET), AutoModel.from_pretrained(NET, dtype=torch.bfloat16).to(dev).eval()
        self.hand, self.jobs = ThreadPoolExecutor(1), []

    @torch.inference_mode()
    def read(self, texts):
        """As yard/words.py does it, here on the card: for each text (tokens, WORDS), half precision"""
        x = self.cut(texts, return_tensors="pt", padding=True, truncation=True, max_length=LONG).to(self.dev)
        h = self.net(**x).last_hidden_state.float()
        return [words_of(a[m], ids[m], self.cut).half().cpu() for a, ids, m in zip(h, x["input_ids"], x["attention_mask"].bool())]

    @torch.inference_mode()
    def spell(self, lines):
        """Every line that is new becomes numbers (words, WORDS), half precision."""
        new = [t for t in dict.fromkeys(lines) if t not in self.known]
        if new:
            x = self.cut(new, return_tensors="pt", padding=True, truncation=True, max_length=48).to(self.dev)
            h = self.net(**x).last_hidden_state.float()
            for t, a, ids, m in zip(new, h, x["input_ids"], x["attention_mask"].bool()):
                self.known[t] = words_of(a[m], ids[m], self.cut).half().cpu().numpy()
        for t in lines:
            self.known.move_to_end(t)
        while len(self.known) > self.room:
            self.known.popitem(last=False)

    def _page(self, lines):
        vec, at, keys, words = [], [], [], 0
        for text, (x, y, w, h) in lines:
            v = self.known[text][: SIGNS - words]
            k = len(v)
            vec.append(v), at.append(np.stack([x + w * (np.arange(k) + 0.5) / max(1, k), np.full(k, y + h / 2), np.full(k, w), np.full(k, h)], 1)), keys.extend((text, j) for j in range(k))
            words += k
        return dict(vec=np.concatenate(vec) if vec else np.zeros((0, WORDS), np.float16), at=np.concatenate(at).astype(np.float32) if at else np.zeros((0, 4), np.float32), keys=keys, lines=[t for t, _ in lines])

    def _read(self, rgb, names):
        L = [[(f(t), at) for t, at in l] for f, l in zip(names, self.reader(rgb))]
        self.spell([t for l in L for t, _ in l])
        return [self._page(l) for l in L]

    def look(self, rgb, whose, names=None):
        """rgb (k, 480, 640, 3), whose: k names one gets back with the pages. names: for each one how a line is said in its own words"""
        if len(whose):
            self.jobs.append((whose, self.hand.submit(self._read, rgb, names or [str] * len(whose))))

    def got(self, wait=True):
        """-> [(whose, page), ..] of all that is read by now, or of all that was begun"""
        out = []
        while self.jobs and (wait or self.jobs[0][1].done()):
            whose, job = self.jobs.pop(0)
            out += zip(whose, job.result())
        return out
