import re
from pathlib import Path

import numpy as np
import torch
from transformers import Owlv2ForObjectDetection, Owlv2Processor

from couch.agent.see import CELL, GH, GW

LOCAL = Path.home() / "models/owlv2-base-patch16-ensemble"
STOP = set("top right left middle centre front side back way ways world objective structure manual screen menu counter marker double exit air can film player".split())


def things(text):
    # the words of the brief that name something physical, by WordNet (no language model)
    import nltk
    try:
        from nltk.corpus import wordnet as wn
        wn.synsets("door")
    except LookupError:
        nltk.download("wordnet", quiet=True)
        from nltk.corpus import wordnet as wn
    phys = wn.synset("physical_entity.n.01")
    up = lambda s: s.closure(lambda x: x.hypernyms() + x.instance_hypernyms())
    out = []
    for w in dict.fromkeys(re.findall(r"[a-z]+", text.lower())):
        lem = wn.morphy(w, "n") if len(w) >= 3 else None
        if not lem or len(lem) < 3 or lem in STOP or lem not in (w, w[:-1], w[:-2]):
            continue
        ss = wn.synsets(lem, pos="n")
        use = {pos: sum(l.count() for s in wn.synsets(wn.morphy(w, pos) or w, pos=pos) for l in s.lemmas() if l.name().lower() in (w, lem)) for pos in "nvar"}
        if ss and phys in up(ss[0]) and use["n"] >= max(use["v"], use["a"], use["r"]):
            out.append(lem)
    n = {}
    for w in re.findall(r"[a-z]+", text.lower()):
        lem = wn.morphy(w, "n") or w
        n[lem] = n.get(lem, 0) + 1
    out = list(dict.fromkeys(out))
    top = max(n[w] for w in out)
    return out, np.array([np.log1p(n[w]) / np.log1p(top) for w in out])


class Words:
    def __init__(self, brief, device, path=None, top=30, floor=0.1):
        self.dev, self.top, self.floor = torch.device(device), top, floor
        src = str(path or (LOCAL if LOCAL.exists() else "google/owlv2-base-patch16-ensemble"))
        self.proc = Owlv2Processor.from_pretrained(src)
        self.model = Owlv2ForObjectDetection.from_pretrained(src).to(self.dev).eval()
        self.words, self.weight = things(brief)
        tok = self.proc(text=[f"a {w}" for w in self.words], return_tensors="pt").to(self.dev)
        with torch.no_grad():
            out = self.model.owlv2.get_text_features(input_ids=tok["input_ids"], attention_mask=tok["attention_mask"])
            self.text = out if torch.is_tensor(out) else out.pooler_output
        self.last = []

    @torch.no_grad()
    def __call__(self, rgb, hud_tok, body_mask):
        h, w = rgb.shape[:2]
        pix = self.proc(images=rgb, return_tensors="pt")["pixel_values"].to(self.dev)
        feats = self.model.image_embedder(pixel_values=pix)[0]
        flat = feats.reshape(1, -1, feats.shape[-1])
        logits = self.model.class_predictor(flat, self.text[None])[0][0].sigmoid()
        boxes = self.model.box_predictor(flat, feats)[0].cpu().numpy() * max(h, w)
        score, word = (logits * torch.from_numpy(self.weight).to(logits)).max(-1)
        order = torch.argsort(score, descending=True)[:self.top].cpu().numpy()
        score, word = score.cpu().numpy(), word.cpu().numpy()
        out, self.last = np.zeros((GH, GW), np.float32), []
        for i in order:
            if score[i] < self.floor:
                break
            cx, cy, bw, bh = boxes[i]
            x0, x1, y0, y1 = cx - bw / 2, cx + bw / 2, cy - bh / 2, cy + bh / 2
            if y0 >= h or bw * bh > 0.4 * h * w or bw * bh < 16:
                continue
            j0, j1, i0, i1 = int(max(x0, 0) // CELL), int(min(x1, w - 1) // CELL) + 1, int(max(y0, 0) // CELL), int(min(y1, h - 1) // CELL) + 1
            cells = np.zeros((GH, GW), bool)
            cells[i0:i1, j0:j1] = True
            if not cells.any() or (cells & (hud_tok | body_mask)).sum() > 0.4 * cells.sum():
                continue
            out[cells] = np.maximum(out[cells], score[i])
            self.last.append((self.words[word[i]], round(float(score[i]), 2), (int(x0), int(y0), int(x1), int(y1))))
        return out
