import io
import json
import os
import re
import threading
import time
import zlib
from collections import deque
from concurrent.futures import Future
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

GRID, KINDS, COUNTERS, WHY = (15, 20), ("frame", "clip", "counter"), ("coins", "stars"), ("event", "uncertain", "random")
STAR = {"text": "the star counter rises by 1", "kind": "counter", "counter": "stars", "gain": 1}
AUTHOR = ("{brief}\n\nYou are System 2 of this agent. System 1 plays in real time and reads these counters off the screen every tick: {counters}. It learns by "
          "reinforcement only from rewards it meets often: a reward it has never received teaches it nothing. You do not steer it; you write its reward for the next "
          "star as an ordered CHAIN of conditions. Each condition is a fact visible on the screen that a small recogniser can check on the agent's own 320x240 frames. "
          "The agent is paid once per life when a condition first holds, more for later ones; every life starts again at the first condition. Write 5-8 conditions "
          "so that each one first holds within about 10-20 s of play after the previous one: the learner meets a condition by trying things, so a step it cannot "
          "stumble on by chance teaches it nothing. The hard part of most stars is one precise interaction with one object (standing on it, hitting it, grabbing "
          "it, entering it): spend most conditions there: the avatar right next to that object, the avatar on, touching, holding or right above it, and each visible "
          "change the interaction causes. Include every counter change the game gives on the way (a special pickup that adds several coins at once is a counter "
          "condition with that gain). After the interaction, include what makes the reward appear and the reward seen up close. Never use a condition that stays "
          "true through long stretches of ordinary play (being inside a level, a room or an area): it carries no progress. The first condition should be one that "
          "ordinary play already meets in many lives. No buttons, no stick directions, no routes or sequences of inputs: only what the screen shows. "
          "Kinds: \"frame\" = true of one frame (where the avatar is, what it stands on or next to, what the screen shows); \"clip\" = a change of one object between "
          "the frame 2 s earlier and now (pushed lower, broken, opened, picked up); \"counter\" = a counter rises by gain at once (one pickup). The last condition is "
          "always the star counter rising by 1. Name every object unambiguously (whose it is or where it is), so no condition can be true of a similar object elsewhere. Prefer facts a single frame shows (where the avatar is, what it stands on, its pose on an object) over changes between two frames: the camera and other things often hide a change, so state each fine step at the precise interaction as a fact one frame can confirm. Stars already taken: {taken}.{notes} Choose the star to take next: the one whose chain this agent can complete "
          "soonest. Reply only JSON: {{\"star\": \"<name>\", \"where\": \"<course or castle>\", \"conditions\": [{{\"text\": \"<at most 15 words>\", \"kind\": "
          "\"frame\" or \"clip\" or \"counter\", \"counter\": \"coins\" or \"stars\" or null, \"gain\": <int or null>}}], \"why\": \"<at most 25 words>\"}}")
RULE = ("Every object in a statement means that object of the objective above, not a similar object elsewhere (another post, platform, door or enemy). A statement "
        "about a change is true only if that object itself changed between EARLIER and NOW; a different view of it because the camera or the avatar moved, or a different "
        "moving object, makes it false. Judge a change in size or height against fixed things right beside the object (ground, fence, wall, "
        "other fixed objects), never by its size on screen: the camera may be nearer or farther in the two frames.")
SHEET = ("{game}\n\n{context}You label frames of this agent's own play. The image shows {n} numbered samples of the game screen, one per row, the number at the top left of each row.{pair} For EVERY sample decide whether "
         "each statement below is true: true, false, or null when the image does not let you tell. True only when the image clearly shows it. " + RULE + "\n{statements}\n"
         "Reply only JSON: a list of {n} objects {{\"sample\": <1-{n}>, \"answers\": [<{m} values, each true, false or null, in statement order>]}}.")
IDENT = " The object in this statement is {obj}: first find {obj} itself in NOW; if only a similar object is there, the statement is false."
PAIR = " Each row shows the frame 2 s EARLIER on the left and the frame NOW on the right; a statement is about NOW unless it describes a change."
LOOK = ("{game}\n\n{context}You label frames of this agent's own play. {what} Is this statement true {about}? \"{text}\" " + RULE + "{ident} Look at the whole image carefully; true only if it clearly holds. Reply only JSON: "
        "{{\"why\": \"<at most 15 words: what the image shows about the statement>\", \"true\": true only if that description states the statement exactly, "
        "false otherwise, or null (the image does not let you tell)}}")
OBJECTS = (" System 1 has detectors for these objects: {names}. Give every condition an \"object\": the one thing visible on the screen that the avatar must "
           "get close to or reach for that condition to hold: its name copied exactly from that list when it is there, otherwise a new name of at most 8 words "
           "for that thing (System 1 learns to detect it from your boxes of its own frames), or null when no single object matters.")
ATTACH = ("A game-playing agent's reward is this ordered chain of conditions: {conds}. Its System 1 has detectors for these objects: {names}. For each condition, "
          "which one thing visible on the screen must the avatar get close to or reach for it to hold? Reply only JSON: {{\"objects\": [one entry per condition, "
          "in order: a name copied exactly from the list, or a new name of at most 8 words for a thing not in the list (System 1 learns to detect it), or null]}}")
BOX = ("{game}\n\nThis is one 640x480 frame of this agent's own play. Answer JSON only: {{\"box\": [x1, y1, x2, y2] or null, \"n\": <int>}}. box = the bounding "
       "box, in pixels of this image, of the \"{name}\" that is nearest to the avatar (the character the player controls); pick the largest one on screen if unsure; "
       "never the icon in the HUD; null if none is visible. n = how many are visible. Be strict: only the object itself.")
ADVISE = ("{brief}\n\nYou are System 2 of this agent. System 1 plays in real time and learns by trying the pad's controls; it recognises on its own when each "
          "condition below holds. Objective: {star} in {where}. Conditions on the way: {conds}. For each condition, say how System 1 should explore WHILE it holds, "
          "using only these controls: stick, {buttons}. \"stick\": \"still\" if the stick should rest at centre while the condition holds because moving would undo it, "
          "otherwise \"free\". \"try\": EVERY button that, pressed while this condition holds, can help bring about the NEXT condition (it may take several "
          "buttons, in any order or combination; think through what the next condition needs). \"avoid\": buttons that would only undo this condition or waste time "
          "there. No sequences, timings or directions. Reply only JSON: {{\"advice\": [one object per condition, in order: {{\"stick\": \"still\" or "
          "\"free\", \"try\": [<button names>], \"avoid\": [<button names>], \"why\": \"<at most 12 words>\"}}]}}")
EMBED, LM, DINO = {}, {}, {}


def read_brief(path):
    import yaml

    return yaml.safe_load(Path(path).read_text())["brief"].strip()


def tri(x):
    if isinstance(x, str):
        x = {"true": True, "yes": True, "false": False, "no": False}.get(x.strip().lower())
    return 1 if x is True else 0 if x is False else -1


def obj(o, names=()):
    o = o.get("object") if isinstance(o, dict) else o
    if not isinstance(o, str) or not o.strip() or o.strip().lower() == "null":
        return None
    o = " ".join(o.split())
    return next((m for m in names if m.lower() == o.lower()), " ".join(o.split()[:8])[:80])


def slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:40] + f"_{zlib.crc32(name.encode()):08x}"


def block(src, ticks=600):
    a, _, t = src.rpartition(":")
    return f"{a}:{int(t) // ticks}" if t.isdigit() else src


def repair(a, names=()):
    if not isinstance(a, dict):
        return None
    out, seen, last = [], set(), dict(STAR)
    for c in a.get("conditions") if isinstance(a.get("conditions"), list) else []:
        text = " ".join(str(c.get("text") or "").split()[:20]) if isinstance(c, dict) else ""
        if not text or c.get("kind") not in KINDS or text.lower() in seen:
            continue
        if c["kind"] == "counter":
            if c.get("counter") == "stars":
                last["text"] = text
                continue
            try:
                gain = int(c.get("gain"))
            except (TypeError, ValueError):
                continue
            if c.get("counter") not in COUNTERS or gain < 1:
                continue
            out.append({"text": text, "kind": "counter", "counter": c["counter"], "gain": gain, "object": obj(c, names)})
        else:
            out.append({"text": text, "kind": c["kind"], "counter": None, "gain": None, "object": obj(c, names)})
        seen.add(text.lower())
    if not out:
        return None
    return {"star": str(a.get("star") or "?")[:80], "where": str(a.get("where") or "")[:80], "conditions": out[:8] + [last], "why": str(a.get("why") or "")[:300]}


def ask_author(s2, brief, taken, notes="", counters=("coins", "stars", "lives", "health"), effort="high", keep=None, objects=()):
    text = AUTHOR.format(brief=brief, counters=", ".join(counters), taken=", ".join(taken) if taken else "none", notes=f" Outcome of the last chain: {notes}" if notes else "")
    text += OBJECTS.format(names=json.dumps(list(objects)))
    if keep:
        text += (f" REVISION: keep the objective {json.dumps(keep)} and revise its chain only. Keep the exact text of every condition the agent reaches (its "
                 "recogniser keeps what it learned); where the count of lives drops sharply from one condition to the next, insert smaller steps it can stumble on; "
                 "drop conditions that never pay after many lives.")
    return s2.ask(text, key="revise" if keep else "author", effort=effort)


def attach(s2, c, names, timeout=300):
    a = s2.ask(ATTACH.format(names=json.dumps(list(names)), conds=json.dumps([q["text"] for q in c["conditions"]])), key="attach", effort="medium").result(timeout)
    got = a.get("objects") if isinstance(a, dict) else None
    if isinstance(got, list) and len(got) == len(c["conditions"]):
        for q, o in zip(c["conditions"], got):
            q["object"] = obj(o, names)
    return c


def advise(s2, brief, c, buttons, effort="high", timeout=600):
    conds = [q["text"] for q in c["conditions"]]
    a = s2.ask(ADVISE.format(brief=brief, star=json.dumps(c["star"]), where=c["where"], conds=json.dumps(conds), buttons=", ".join(buttons)), key="advise", effort=effort).result(timeout)
    got = a.get("advice") if isinstance(a, dict) else None
    return clean(got, len(conds), buttons) | {"answer": a}


def clean(got, n, buttons):
    out = []
    for g in got if isinstance(got, list) and len(got) == n else [{}] * n:
        g = g if isinstance(g, dict) else {}
        pick = lambda k: sorted({b for b in g.get(k) or [] if b in buttons}) if isinstance(g.get(k), list) else []
        out.append({"still": g.get("stick") == "still" or g.get("still") is True, "try": pick("try"), "avoid": [b for b in pick("avoid") if b not in pick("try")]})
    return {"advice": out}


def author(s2, brief, taken, notes="", effort="high", timeout=600, objects=()):
    a = ask_author(s2, brief, taken, notes, effort=effort, objects=objects).result(timeout)
    c = repair(a, objects)
    return c | {"answer": a} if c else None


def embed(texts, name="unsloth/embeddinggemma-300m", dim=64, seed=0):
    for t in dict.fromkeys(texts):
        if t in EMBED:
            continue
        if not LM:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            from transformers import AutoModel, AutoTokenizer

            lm = AutoModel.from_pretrained(name, dtype=torch.float32).eval()
            LM.update(tok=AutoTokenizer.from_pretrained(name), lm=lm, P=torch.randn(lm.config.hidden_size, dim, generator=torch.Generator().manual_seed(seed)))
        with torch.no_grad():
            b = LM["tok"]([t], return_tensors="pt")
            h, m = LM["lm"](**b).last_hidden_state, b["attention_mask"][..., None].float()
            EMBED[t] = F.normalize(((h * m).sum(1) / m.sum(1)) @ LM["P"], dim=-1)[0].numpy().astype(np.float32)
    return np.stack([EMBED[t] for t in texts]) if len(texts) else np.zeros((0, dim), np.float32)


class Judge(nn.Module):
    def __init__(self, texts, kinds, d=768, h=128):
        super().__init__()
        self.texts, self.kinds, self.thr, self.trig, self.report = list(texts), list(kinds), np.full(len(texts), np.inf), np.full(len(texts), np.inf), []
        self.net = nn.Sequential(nn.Conv2d(2 * d, h, 1), nn.GELU(), nn.Conv2d(h, h, 3, 2, 1), nn.GELU())
        self.out = nn.Sequential(nn.Dropout(0.2), nn.Linear(2 * h, len(texts)))
        self.register_buffer("mu", torch.zeros(2 * d))
        self.register_buffer("sd", torch.ones(2 * d))

    def forward(self, cur, prev):
        x = (torch.cat([cur, prev], -1).float() - self.mu) / self.sd
        y = self.net(x.view(len(x), *GRID, -1).permute(0, 3, 1, 2))
        return self.out(torch.cat([y.mean((2, 3)), y.amax((2, 3))], 1))

    def state(self):
        return {"texts": self.texts, "kinds": self.kinds, "d": self.mu.numel() // 2, "h": self.out[1].in_features // 2, "state": self.state_dict(), "thr": self.thr.tolist(), "trig": self.trig.tolist(), "report": self.report}

    def save(self, path):
        torch.save(self.state(), path)

    @classmethod
    def load(cls, v, device="cpu"):
        v = v if isinstance(v, dict) else torch.load(v, map_location="cpu", weights_only=False)
        j = cls(v["texts"], v["kinds"], v["d"], v["h"])
        j.load_state_dict(v["state"])
        j.thr, j.trig, j.report = np.array(v["thr"], float), np.array(v.get("trig", v["thr"]), float), v["report"]
        return j.to(device).eval()


def auc(s, y):
    if y.all() or not y.any():
        return None
    r = np.argsort(np.argsort(s)) + 1
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def fit_judge(cur, prev, labels, texts, kinds, groups=None, steps=None, batch=128, lr=1e-3, device="cuda", seed=0, held=0.2, prec=0.85, need=5, trig=0.6):
    torch.manual_seed(seed)
    dev, lab = torch.device(device), np.asarray(labels, np.int8)
    g = np.asarray(groups if groups is not None else np.arange(len(lab)).astype(str))
    u = np.unique(g)
    ho = np.random.default_rng(seed).choice(u, max(1, int(round(held * len(u)))), replace=False)
    te = np.isin(g, ho)
    tr, te = np.flatnonzero(~te), np.flatnonzero(te)
    C, P, Y = torch.as_tensor(cur, device=dev), torch.as_tensor(prev, device=dev), torch.as_tensor(lab, device=dev).float()
    j = Judge(texts, kinds, C.shape[-1]).to(dev)
    s = torch.as_tensor(np.random.default_rng(seed).choice(tr, min(len(tr), 512), replace=False), device=dev)
    x = torch.cat([C[s], P[s]], -1).float().flatten(0, 1)
    j.mu.copy_(x.mean(0))
    j.sd.copy_(x.std(0) + 1e-6)
    del x
    Yt = Y[tr]
    pos, neg = (Yt == 1).sum(0).clamp(min=1), (Yt == 0).sum(0).clamp(min=1)
    wp, wn = (pos + neg) / (2 * pos), (pos + neg) / (2 * neg)
    steps = steps or max(200, 30 * len(tr) // batch)
    opt = torch.optim.AdamW(j.parameters(), lr, weight_decay=0.05)
    idx = torch.as_tensor(tr, device=dev)
    j.train()
    for k in range(steps):
        i = idx[torch.randint(len(idx), (batch,), device=dev)]
        y = Y[i]
        m = y >= 0
        with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
            lg = j(C[i], P[i]).float()
        w = torch.where(y == 1, wp, wn) * m
        loss = (F.binary_cross_entropy_with_logits(lg, y.clamp(min=0), reduction="none") * w).sum() / m.sum().clamp(min=1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        for q in opt.param_groups:
            q["lr"] = lr * 0.5 * (1 + np.cos(np.pi * (k + 1) / steps))
    j.eval()
    with torch.no_grad():
        S = torch.cat([torch.sigmoid(j(C[te[a:a + 256]], P[te[a:a + 256]]).float()) for a in range(0, len(te), 256)]).cpu().numpy() if len(te) else np.zeros((0, len(texts)))
    rep = []
    for k, t in enumerate(texts):
        yk, lt = lab[te, k], lab[tr, k]
        sk, yy = S[yk >= 0, k], yk[yk >= 0] == 1
        row = {"text": t, "kind": kinds[k], "pos": int((lt == 1).sum()), "neg": int((lt == 0).sum()), "held_pos": int(yy.sum()), "held_n": int(len(yy)), "auc": auc(sk, yy), "thr": None, "prec": None, "rec": None}
        if yy.sum() >= need:
            o = np.argsort(-sk)
            tp = np.cumsum(yy[o])
            ok = np.flatnonzero(tp / np.arange(1, len(o) + 1) >= prec)
            low = np.flatnonzero(tp / np.arange(1, len(o) + 1) >= trig)
            if len(low):
                j.trig[k] = float(sk[o][low.max()])
                row |= {"trig": round(j.trig[k], 4), "trig_rec": round(float(tp[low.max()] / yy.sum()), 3)}
            if len(ok):
                c = ok.max()
                j.thr[k] = float(sk[o][c])
                row |= {"thr": round(j.thr[k], 4), "prec": round(float(tp[c] / (c + 1)), 3), "rec": round(float(tp[c] / yy.sum()), 3)}
        rep.append(row)
    j.report = rep
    return j.state() | {"held": ho.tolist()}


def pooled(cur):
    f = np.asarray(cur, np.float32).mean(0)
    return f / (np.linalg.norm(f) + 1e-6)


def board(rows, pair):
    h, w = rows[0][0].shape[:2]
    img = Image.new("RGB", ((2 if pair else 1) * w, len(rows) * (h + 14)))
    d = ImageDraw.Draw(img)
    for k, (now, before) in enumerate(rows):
        y = k * (h + 14)
        if pair:
            img.paste(Image.fromarray(before if before is not None else np.zeros_like(now)), (0, y + 14))
            d.text((w + 4, y + 1), "NOW", fill=(255, 255, 0))
        img.paste(Image.fromarray(now), ((w if pair else 0), y + 14))
        d.text((4, y + 1), f"#{k + 1}" + ("  EARLIER" if pair else ""), fill=(255, 255, 0))
    return np.asarray(img)


def jpg(rgb):
    if rgb is None:
        return b""
    b = io.BytesIO()
    Image.fromarray(rgb).save(b, "JPEG", quality=90)
    return b.getvalue()


def unjpg(b):
    return np.asarray(Image.open(io.BytesIO(b)).convert("RGB")) if len(b) else None


def parse_sheet(a, n, m):
    out = [None] * n
    a = next((v for v in a.values() if isinstance(v, list)), None) if isinstance(a, dict) else a
    for o in a if isinstance(a, list) else []:
        try:
            k = int(o.get("sample")) - 1
        except (TypeError, ValueError, AttributeError):
            continue
        v = o.get("answers")
        if 0 <= k < n and isinstance(v, list) and len(v) == m:
            out[k] = [tri(x) for x in v]
    return out


def parse_look(a):
    return tri(a.get("true")) if isinstance(a, dict) else -1


def parse_box(a, w=GRID[1] * 16, h=GRID[0] * 16):
    b = a.get("box", False) if isinstance(a, dict) else False
    if b is None or b is False:
        return b
    try:
        x1, y1, x2, y2 = (max(0.0, min(float(v) / 2, m)) for v, m in zip(b, (w, h, w, h), strict=True))
    except (TypeError, ValueError):
        return False
    return (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else False


def pack(bs, key="jpg", off="off"):
    return {key: np.frombuffer(b"".join(bs), np.uint8), off: np.cumsum([0] + [len(b) for b in bs])}


def encode(frames, device, batch=32):
    from couch.perception.encoder import NAME, prep

    if device not in DINO:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from transformers import AutoModel

        DINO[device] = AutoModel.from_pretrained(NAME, dtype=torch.float32).to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
    with torch.no_grad():
        return torch.cat([DINO[device](pixel_values=prep(np.ascontiguousarray(frames[a:a + batch]), device).to(torch.bfloat16)).last_hidden_state[:, 5:].half() for a in range(0, len(frames), batch)])


def mirror(frames, device, batch=32):
    return encode(frames[:, :, ::-1], device, batch)


def patches(jpgs, device, fallback=None, chunk=256):
    idx = [k for k, b in enumerate(jpgs) if len(b)]
    out = [None] * len(jpgs)
    for a in range(0, len(idx), chunk):
        part = idx[a:a + chunk]
        for k, v in zip(part, encode(np.stack([unjpg(jpgs[k]) for k in part]), device).cpu().numpy()):
            out[k] = v.copy()
    return [o if o is not None else fallback[k] for k, o in enumerate(out)]


class Labeller:
    def __init__(self, s2=None, path=None, game="", cap=3000, rate=40, per=4, wait=60.0, every=180.0, queue=128, inflight=24, focus=0.7, seed=0, objects=None, boxes=0.5, ocap=3000, device=None, compact=True):
        self.s2, self.game, self.cap, self.rate, self.per, self.wait, self.every, self.inflight = s2, game, cap, rate, per, wait, every, inflight
        self.context = ""
        self.device, self.compact = device or ("cuda" if torch.cuda.is_available() else "cpu"), compact
        self.path, self.objects, self.boxes, self.ocap = Path(path) if path else None, Path(objects) if objects else None, boxes, ocap
        self.q, self.bq, self.objs = {w: deque(maxlen=2 * queue if w == "random" else queue) for w in WHY}, deque(maxlen=2 * queue), {}
        self.focus, self.rng, self.banks, self.seen = focus, np.random.default_rng([seed, 43]), {}, set()
        self.audits, self.looks, self.jobs, self.sent = deque(maxlen=64), deque(), [], deque()
        self.verifies = deque()
        self.store, self.hist, self.conf, self.kinds = [], {}, {}, {}
        self.calls = {"sheet": 0, "look": 0, "audit": 0, "verify": 0, "box": 0, "failed": 0}
        self.lock, self.saving, self.last, self.flush, self.alive = threading.Lock(), threading.Lock(), time.time(), False, s2 is not None
        if self.path is not None and self.path.exists():
            self.load(self.path)
        if self.objects is not None and self.objects.exists():
            self.load_objects()
        if self.alive:
            threading.Thread(target=self.loop, daemon=True).start()

    def offer(self, i, tick, frame, cur, prev, why, conds, before=None, src=None):
        s = {"now": frame, "before": before, "cur": cur, "prev": prev, "why": why, "conds": tuple(conds), "src": src or f"env{i}:{tick}", "t": time.time(), "lab": {}, "wait": 0, "f": pooled(cur)}
        with self.lock:
            self.q[why].append(s)
            if self.pending():
                self.bq.append(s)
            else:
                self.bq.clear()

    def want(self, name, texts=()):
        with self.lock:
            o = self.objs.setdefault(name, {"slug": slug(name), "rows": [], "texts": set(), "fit": False, "report": None})
            o["texts"] |= set(texts)

    def pending(self):
        return [k for k, o in self.objs.items() if not o["fit"] and len(o["rows"]) < self.ocap]

    def nbox(self, name):
        return len(self.banks.get(("box", name), ()))

    def audit(self, i, tick, cond, frame, cur, prev, before=None, obj=None):
        with self.lock:
            self.audits.append({"now": frame, "before": before, "cur": cur, "prev": prev, "why": "paid", "conds": (tuple(cond),), "src": f"env{i}:{tick}", "t": time.time(), "lab": {}, "wait": 0, "obj": obj})

    def verify(self, i, tick, cond, frame, cur, prev, before=None, obj=None):
        f = Future()
        with self.lock:
            self.verifies.append({"now": frame, "before": before, "cur": cur, "prev": prev, "why": "verify", "conds": (tuple(cond),), "src": f"env{i}:{tick}", "t": time.time(), "lab": {}, "wait": 0, "fut": f, "obj": obj})
        return f

    def precision(self, t):
        h = self.hist.get(t)
        return float(np.mean(h)) if h else None

    def suspended(self, t):
        h = self.hist.get(t)
        return h is not None and len(h) >= 8 and float(np.mean(h)) < 0.75

    def positives(self, t):
        return sum(s["lab"].get(t) == 1 for s in self.store)

    def busy(self):
        return len(self.jobs) + len(self.looks) + len(self.audits) + len(self.verifies) + sum(len(q) for q in self.q.values())

    def loop(self):
        while self.alive:
            try:
                self.step()
            except Exception as e:
                print(json.dumps({"labeller_error": f"{type(e).__name__} {str(e)[:200]}"}), flush=True)
            time.sleep(0.2)

    def step(self):
        now = time.time()
        for job in [j for j in self.jobs if j[0].done()]:
            self.jobs.remove(job)
            self.finish(*job)
        while self.sent and now - self.sent[0][0] > 60:
            self.sent.popleft()
        while len(self.sent) < self.rate and len(self.jobs) < self.inflight:
            job = self.next(now)
            if job is None:
                break
            self.sent.append((now, job[1]))
            self.jobs.append(job)
        if self.path is not None and now - self.last > self.every:
            self.save()

    def next(self, now):
        with self.lock:
            while self.verifies:
                s = self.verifies.popleft()
                if not s["fut"].cancelled():
                    return self.look(s, *s["conds"][0], "verify")
            if self.audits:
                s = self.audits.popleft()
                return self.look(s, *s["conds"][0], "audit")
            if self.looks:
                return self.look(*self.looks.popleft(), "look")
            todo = self.pending() if self.bq and sum(t == "box" for _, t in self.sent) < self.boxes * self.rate else []
            if todo:
                return self.box(min(todo, key=lambda k: (self.nbox(k), len(self.objs[k]["rows"]))))
            head = next((q[0] for q in self.q.values() if q), None)
            if head is None:
                return None
            batch = [s for q in self.q.values() for s in q if s["conds"] == head["conds"]][:self.per]
            known = [t for t, _ in head["conds"] if t in self.banks]
            if head["why"] == "random" and known and self.rng.random() < self.focus:
                t = min(known, key=lambda t: len(self.banks[t]))
                cand = [s for s in self.q["random"] if s["conds"] == head["conds"]]
                batch = [cand[k] for k in np.argsort(-(np.stack([s["f"] for s in cand]) @ self.banks[t].T).max(1))[:self.per]]
            if len(batch) < self.per and not self.flush and now - min(s["t"] for s in batch) < self.wait:
                return None
            for w, q in self.q.items():
                keep = [s for s in q if all(s is not b for b in batch)]
                q.clear()
                q.extend(keep)
        conds = head["conds"]
        pair = any(k == "clip" for _, k in conds)
        lines = "\n".join(f"{k + 1}. {t}" + (" (a change from EARLIER to NOW)" if kd == "clip" else "") for k, (t, kd) in enumerate(conds))
        self.calls["sheet"] += 1
        return self.s2.ask(SHEET.format(game=self.game, context=self.context, n=len(batch), pair=PAIR if pair else "", statements=lines, m=len(conds)), [board([(s["now"], s["before"]) for s in batch], pair)], key="sheet"), "sheet", batch

    def look(self, s, text, kind, tag):
        pair = kind == "clip"
        what = "The image shows an EARLIER frame (left) and the frame NOW (right) of the game screen." if pair else "The image shows one frame of the game screen."
        self.calls[tag] += 1
        img = board([(s["now"], s["before"])], True) if pair else s["now"]
        return self.s2.ask(LOOK.format(game=self.game, context=self.context, what=what, about="of the change from EARLIER to NOW" if pair else "of this frame", text=text,
                                        ident=IDENT.format(obj=s["obj"]) if s.get("obj") else ""), [img], key=tag), tag, (s, text)

    def box(self, name):
        o, bank = self.objs[name], self.banks.get(("box", name))
        if bank is None and any(t in self.banks for t in o["texts"]):
            bank = np.vstack([self.banks[t] for t in o["texts"] if t in self.banks])
        k = int((np.stack([s["f"] for s in self.bq]) @ bank.T).max(1).argmax()) if bank is not None and self.rng.random() < self.focus else 0
        s = self.bq[k]
        del self.bq[k]
        self.calls["box"] += 1
        return self.s2.ask(BOX.format(game=self.game, name=name), [s["now"]], key="box"), "box", (s, name)

    def finish(self, f, tag, x):
        try:
            a = f.result()
        except Exception:
            a = None
        self.calls["failed"] += a is None
        if tag == "box":
            s, name = x
            b = parse_box(a)
            if b is not False:
                row = {"cur": s["cur"], "box": b, "src": s["src"], "jpg": jpg(s["now"]), "saved": False}
                with self.lock:
                    self.objs[name]["rows"].append(row)
                    if b is not None:
                        self.grow(("box", name), s["f"])
            return
        if tag == "sheet":
            conds = x[0]["conds"]
            for s, ans in zip(x, parse_sheet(a, len(x), len(conds))):
                if ans is None:
                    continue
                for (t, kd), v in zip(conds, ans):
                    s["lab"][t] = v
                    if v == 1:
                        s["wait"] += 1
                        self.looks.append((s, t, kd))
                if not s["wait"]:
                    self.commit(s)
            return
        s, t = x
        v = parse_look(a)
        if tag == "look":
            c = self.conf.setdefault(t, [0, 0])
            c[0], c[1] = c[0] + (v >= 0), c[1] + (v == 1)
            s["lab"][t], s["wait"] = v, s["wait"] - 1
            if not s["wait"]:
                self.commit(s)
        elif tag == "verify":
            if v >= 0:
                s["lab"] = {t: v}
                self.commit(s)
            f = s["fut"]
            if f.set_running_or_notify_cancel():
                f.set_result(v)
        elif v >= 0:
            self.hist.setdefault(t, deque(maxlen=20)).append(v)
            s["lab"] = {t: v}
            self.commit(s)

    def commit(self, s):
        row = {"cur": s["cur"], "prev": s["prev"], "lab": dict(s["lab"]), "why": s["why"], "src": s["src"], "jpg": jpg(s["now"]), "bjpg": jpg(s["before"]), "saved": False}
        with self.lock:
            self.kinds |= dict(s["conds"])
            self.store.append(row)
            for t, v in row["lab"].items():
                if v == 1:
                    self.grow(t, pooled(row["cur"]))
            self.evict()

    def grow(self, t, f):
        self.banks[t] = f[None] if t not in self.banks else np.vstack([self.banks[t], f[None]])

    def evict(self):
        while len(self.store) > self.cap:
            del self.store[next((k for k, x in enumerate(self.store) if 1 not in x["lab"].values()), 0)]

    def save(self):
        with self.saving:
            self.last = time.time()
            self.write()

    def write(self):
        with self.lock:
            new = [s for s in self.store if not s["saved"]]
            objs = {k: [r for r in o["rows"] if not r["saved"]] for k, o in self.objs.items()}
            for s in new + [r for v in objs.values() for r in v]:
                s["saved"] = True
        if new and self.path is not None:
            self.part(self.path, **({} if self.compact else {"cur": np.stack([s["cur"] for s in new]), "prev": np.stack([s["prev"] for s in new])}), lab=np.array([json.dumps(s["lab"]) for s in new]),
                      why=np.array([s["why"] for s in new]), src=np.array([s["src"] for s in new]), kinds=np.array(json.dumps(self.kinds)),
                      **pack([s["jpg"] for s in new]), **pack([s["bjpg"] for s in new], "bjpg", "boff"))
        for k, rows in objs.items():
            if rows and self.objects is not None:
                self.part(self.objects / self.objs[k]["slug"], name=np.array(k), **({} if self.compact else {"cur": np.stack([r["cur"] for r in rows])}), src=np.array([r["src"] for r in rows]),
                          box=np.array([r["box"] or (np.nan,) * 4 for r in rows], np.float32), **pack([r["jpg"] for r in rows]))

    def part(self, d, **arrays):
        d.mkdir(parents=True, exist_ok=True)
        out = d / f"part_{len(list(d.glob('part_*.npz'))):05d}.npz"
        tmp = out.with_suffix(".tmp")
        with open(tmp, "wb") as fh:
            np.savez(fh, **arrays)
        os.replace(tmp, out)
        self.seen.add(str(out.resolve()))

    def load_objects(self):
        for f in sorted(self.objects.glob("*/part_*.npz")):
            z = np.load(f)
            name, box, src, j, o = str(z["name"]), z["box"], z["src"], z["jpg"], z["off"]
            cur = [x.copy() for x in z["cur"]] if "cur" in z.files else patches([j[o[k]:o[k + 1]].tobytes() for k in range(len(src))], self.device)
            self.want(name)
            with self.lock:
                for k in range(len(src)):
                    b = None if np.isnan(box[k]).any() else tuple(box[k].tolist())
                    self.objs[name]["rows"].append({"cur": cur[k], "box": b, "src": str(src[k]), "jpg": j[o[k]:o[k + 1]].tobytes(), "saved": True})
                    if b is not None:
                        self.grow(("box", name), pooled(cur[k]))

    def load(self, path):
        p = Path(path)
        for f in sorted(p.glob("part_*.npz")) if p.is_dir() else [p]:
            if str(f.resolve()) in self.seen:
                continue
            self.seen.add(str(f.resolve()))
            z = np.load(f)
            lab, why, src, j, o, bj, bo = (z[k] for k in ("lab", "why", "src", "jpg", "off", "bjpg", "boff"))
            if "cur" in z.files:
                cur, prev = [x.copy() for x in z["cur"]], [x.copy() for x in z["prev"]]
            else:
                cur = patches([j[o[k]:o[k + 1]].tobytes() for k in range(len(src))], self.device)
                prev = patches([bj[bo[k]:bo[k + 1]].tobytes() for k in range(len(src))], self.device, cur)
            with self.lock:
                self.kinds |= json.loads(str(z["kinds"]))
                self.store.extend({"cur": cur[k], "prev": prev[k], "lab": json.loads(str(lab[k])), "why": str(why[k]), "src": str(src[k]), "jpg": j[o[k]:o[k + 1]].tobytes(),
                                   "bjpg": bj[bo[k]:bo[k + 1]].tobytes(), "saved": True} for k in range(len(src)))
                for k in range(len(src)):
                    for t, v in json.loads(str(lab[k])).items():
                        if v == 1:
                            self.grow(t, pooled(cur[k]))
                self.evict()

    def tensors(self, texts, device, rows=None):
        with self.lock:
            st = list(self.store) if rows is None else [self.store[k] for k in rows]
        shape = st[0]["cur"].shape if st else (GRID[0] * GRID[1], 768)
        cur, prev = (torch.empty((len(st),) + tuple(shape), dtype=torch.float16, device=device) for _ in range(2))
        for a in range(0, len(st), 256):
            cur[a:a + 256] = torch.from_numpy(np.stack([s["cur"] for s in st[a:a + 256]]))
            prev[a:a + 256] = torch.from_numpy(np.stack([s["prev"] for s in st[a:a + 256]]))
        lab = np.array([[s["lab"].get(t, -1) for t in texts] for s in st], np.int8).reshape(len(st), len(texts))
        return cur, prev, lab, [s["src"].split(":")[0] for s in st]

    def stats(self):
        return {"labelled": len(self.store), "queued": {w: len(q) for w, q in self.q.items()} | {"looks": len(self.looks), "audits": len(self.audits), "verifies": len(self.verifies), "boxes": len(self.bq)}, "inflight": len(self.jobs), "calls": dict(self.calls)}

    def close(self):
        self.alive = False
        if self.path is not None:
            self.save()


class Chain:
    def __init__(self, n, s2=None, brief="", run=None, chain=None, judge=None, stores=(), taken=(), share=(), device="cuda", rate=40, base=1 / 30, hold=3, lag=20, band=0.3, cool=50, top=32.0, seed=0, embedder=embed,
                 objects=(), pw=2.0, ph=48.0, gamma=0.998, boxes=0.5, flip=mirror, compact=True, verify=False, pot=False, recent=100, probe=0, dwell=0.0, warm=False, advice=None, buttons=(), stay=0.0, linger=3, opt=0.0, opt_len=(8, 25), kick=False, ahead=0, strong=None, strong_min=32.0):
        self.n, self.s2, self.brief, self.dev, self.run = n, s2, brief, torch.device(device), Path(run) if run else None
        self.base, self.need, self.lag, self.band, self.cool, self.top, self.embedder = base, hold, lag, band, cool, top, embedder
        self.verify, self.pending, self.pot, self.recent, self.seen, self.probe = verify, [None] * n, pot, recent, np.full((n, 64), -10 ** 9), probe
        self.life, self.anchor, self.cand, self.probes = np.zeros(n, int), [{} for _ in range(n)], [None] * n, [[] for _ in range(n)]
        self.dwell = dwell
        self.rng = np.random.default_rng([seed, 41])
        if warm:
            encode(np.zeros((1, 240, 320, 3), np.uint8), str(self.dev))
        self.lab = Labeller(s2, self.run / "store" if self.run else None, brief, rate=rate, objects=self.run / "objects" if self.run else None, boxes=boxes, device=str(self.dev), compact=compact)
        self.share, self.flip, self.ver, self.built = tuple(share), flip, 0, 0
        from couch.agent.spot import Spot

        self.spots = []
        for o in [*objects, *(sorted(self.run.glob("objects/*/head.pt")) if self.run else ())]:
            sp = Spot(o, device)
            if sp.text not in [s.text for s in self.spots]:
                self.spots.append(sp)
        self.names, self.pw, self.ph, self.gamma = [sp.text for sp in self.spots], pw, ph, gamma
        for k in self.names:
            if k in self.lab.objs:
                self.lab.objs[k]["fit"] = True
        self.best, self.phi = [{} for _ in range(n)], np.zeros(n)
        for p in stores:
            self.lab.load(p)
        self.chains, self.asks, key = [], {}, frozenset(taken)
        chain = json.loads(Path(chain).read_text()) if isinstance(chain, (str, Path)) else chain
        chain = chain or (author(s2, brief, sorted(key), objects=self.known()) if s2 is not None else None)
        if chain is None:
            raise RuntimeError("System 2 wrote no chain")
        if s2 is not None and not any("object" in q for q in chain["conditions"]):
            chain = attach(s2, chain, self.known())
            if self.run is not None:
                self.run.mkdir(parents=True, exist_ok=True)
                (self.run / "chain_objects.json").write_text(json.dumps(chain, indent=1))
        self.buttons, self.stay, self.linger, self.advice = tuple(buttons), stay, linger, {}
        self.adv, self.adv_t, self.stays, self.last_stay, self.held = np.full(n, -1), np.zeros(n, int), [[] for _ in range(n)], np.zeros(n, int), 0
        self.opt, self.opt_len, self.opt_k, self.opt_left, self.adv_h, self.opts = opt, opt_len, np.full(n, -1), np.zeros(n, int), np.full(n, -1), 0
        self.kick, self.kicked = kick, np.zeros(n, bool)
        self.ahead = ahead
        self.strong, self.strong_min, self.sp, self.strong_n, self.strong_no = strong, strong_min, {}, 0, 0
        self.asks[key] = self.add(chain, key)
        if advice is not None:
            self.advise(self.asks[key], advice)
        self.cid, self.stage, self.age, self.wait, self.hold = np.zeros(n, int), np.zeros(n, int), np.zeros(n, int), np.zeros(n, int), np.zeros((n, 16), int)
        self.taken, self.smax = [key] * n, np.full(n, -1)
        self.rev = None
        self.ring, self.frames, self.t, self.head, self.fitting = None, [None] * (lag + 1), 0, (None, {}, np.zeros(0)), False
        self.trig = np.zeros(0)
        if judge:
            self.set(Judge.load(judge, self.dev))

    def add(self, c, key):
        c = {k: c[k] for k in ("star", "where", "conditions", "why")} | {"key": key, "goal": self.embedder([q["text"] for q in c["conditions"]]), "lives": 0, "ticks": 0, "reached": np.zeros(len(c["conditions"]), int),
                                                                         "obj": self.index(c["conditions"])}
        for o in dict.fromkeys(q.get("object") for q in c["conditions"]):
            if o and o not in self.names:
                self.lab.want(o, [q["text"] for q in c["conditions"] if q.get("object") == o and q["kind"] != "counter"])
        self.chains.append(c)
        self.lab.context = f"The agent's objective is {json.dumps(c['star'])} in {c['where']}; its steps: " + "; ".join(q["text"] + (f" (object: {q['object']})" if q.get("object") else "") for q in c["conditions"]) + ". "
        if self.run is not None:
            self.run.mkdir(parents=True, exist_ok=True)
            with open(self.run / "chains.jsonl", "a") as fh:
                fh.write(json.dumps({k: c[k] for k in ("star", "where", "conditions", "why")} | {"taken": sorted(key), "index": len(self.chains) - 1}) + "\n")
        return len(self.chains) - 1

    def advise(self, ci, src="ask"):
        c, a = self.chains[ci], None
        if src != "ask" and Path(src).exists():
            a = json.loads(Path(src).read_text())
            a = a if len(a.get("advice", [])) == len(c["conditions"]) else None
        if a is None and self.s2 is not None:
            a = advise(self.s2, self.brief, c, self.buttons)
        if a is None:
            return
        self.advice[ci] = clean(a["advice"], len(c["conditions"]), self.buttons)["advice"]
        if self.run is not None:
            with open(self.run / "advice.jsonl", "a") as fh:
                fh.write(json.dumps({"chain": ci, "star": c["star"], "advice": self.advice[ci], "answer": a.get("answer")}) + "\n")

    def advised(self):
        n, nb = self.n, len(self.buttons)
        still, tr, av = np.zeros(n, bool), np.zeros((n, nb), bool), np.zeros((n, nb), bool)
        for i in np.flatnonzero(self.adv >= 0):
            adv = self.advice.get(int(self.cid[i]), [])
            if self.adv[i] < len(adv):
                a = adv[self.adv[i]]
                still[i], tr[i], av[i] = a["still"], [b in a["try"] for b in self.buttons], [b in a["avoid"] for b in self.buttons]
        return still, tr, av

    def holdstep(self, ci):
        adv, conds = self.advice.get(int(ci), []), self.chains[int(ci)]["conditions"]
        ks = [k for k in range(min(len(conds), len(adv))) if adv[k]["still"] and adv[k]["try"] and conds[k]["kind"] == "frame" and self.chains[int(ci)]["obj"][k] >= 0]
        if not ks:
            return -1, []
        k = ks[0]
        new = [b for b in adv[k]["try"] if not (k and b in adv[k - 1]["try"])]
        return k, new or adv[k]["try"]

    def after(self, act):
        if not self.kick:
            return
        act = np.asarray(act)
        for i in range(self.n):
            k, keys = self.holdstep(self.cid[i])
            if k >= 0 and self.phi[i] >= 0.5 and any(act[i, 1 + self.buttons.index(b)] for b in keys):
                self.kicked[i] = True

    def free(self, lives=20):
        return np.array([self.chains[k]["lives"] >= lives and self.chains[k]["reached"].sum() == 0 for k in self.cid])

    def index(self, conds):
        return np.array([self.names.index(q["object"]) if q.get("object") in self.names else -2 if q.get("object") else -1 for q in conds])

    def known(self):
        return list(dict.fromkeys(self.names + list(self.lab.objs)))

    def set(self, judge):
        self.head = (judge, {t: k for k, t in enumerate(judge.texts)}, np.asarray(judge.thr, float))
        self.trig = np.minimum(np.asarray(getattr(judge, "trig", judge.thr), float), self.head[2])

    def revise(self):
        if self.s2 is None or self.rev is not None:
            return
        c = self.chains[int(np.bincount(self.cid).argmax())]
        self.rev = (c["key"], ask_author(self.s2, self.brief, sorted(c["key"]), self.notes(), keep=c["star"], objects=self.known()))

    def poll(self):
        if self.built != self.ver:
            self.built = self.ver
            for c in self.chains:
                c["obj"] = self.index(c["conditions"])
        if self.rev is not None and self.rev[1].done():
            key, f = self.rev
            self.rev, c = None, repair(f.result(), self.known())
            if c:
                self.asks[key] = k = self.add(c, key)
                for i in range(self.n):
                    if self.taken[i] == key:
                        self.cid[i], self.stage[i], self.hold[i], self.adv[i] = k, 0, 0, -1
        for i in range(self.n):
            key = self.taken[i]
            if key == self.chains[self.cid[i]]["key"]:
                continue
            a = self.asks.get(key)
            if isinstance(a, Future) and a.done():
                c = repair(a.result(), self.known())
                a = self.asks[key] = self.add(c, key) if c else time.time()
            if (a is None or (isinstance(a, float) and time.time() - a > 120)) and self.s2 is not None:
                self.asks[key] = ask_author(self.s2, self.brief, sorted(key), self.notes(), objects=self.known())
            elif isinstance(a, int):
                self.cid[i], self.stage[i], self.hold[i], self.adv[i] = a, 0, 0, -1
                if self.advice and a not in self.advice and self.s2 is not None:
                    self.advice[a] = []
                    threading.Thread(target=self.advise, args=(a,), daemon=True).start()

    def __call__(self, patches, frames, hud, d, alive):
        n, L = self.n, self.lag + 1
        d, alive = np.asarray(d, bool), np.asarray(alive, bool)
        hud = hud or {}
        picks, star, stars = np.asarray(hud.get("picks", np.zeros(n, int))), np.asarray(hud.get("star", np.zeros(n, bool)), bool), np.asarray(hud.get("stars", np.full(n, -1)))
        self.poll()
        if self.ring is None:
            self.ring = torch.zeros((L,) + tuple(patches.shape), dtype=torch.float16, device=patches.device)
        self.ring[self.t % L].copy_(patches)
        self.frames[self.t % L] = frames.copy() if self.verify else frames
        self.age = np.where(d, 0, self.age) + 1
        ok = torch.as_tensor(self.age > self.lag, device=patches.device)
        prev, before = torch.where(ok[:, None, None], self.ring[(self.t + 1) % L], patches.half()), self.frames[(self.t + 1) % L]
        self.t += 1
        judge, col, thr = self.head
        with torch.no_grad():
            prob = torch.sigmoid(judge(patches, prev).float()).cpu().numpy() if judge is not None else None
        self.program_facts = {text: prob[:, j] for text, j in col.items()} if prob is not None else {}
        r, ev, goal = np.zeros(n, np.float32), np.zeros(n, bool), np.zeros((n, self.chains[0]["goal"].shape[1]), np.float32)
        confirmed = []
        spots = self.spots
        size = np.zeros((n, len(spots)), np.float32)
        with torch.no_grad():
            self.program_boxes = {}
            js = range(len(spots)) if getattr(self, "program", False) else {int(j) for ci in np.unique(self.cid) for j in self.chains[ci]["obj"] if 0 <= j < len(spots)}
            for j in js:
                p, b, h = spots[j](patches)
                size[:, j] = (h * (p >= spots[j].thr)).float().cpu().numpy()
                if getattr(self, "program", False):
                    self.program_boxes[spots[j].text] = torch.stack([b[:, 0], b[:, 1] - h / 2, h * 0, h, b[:, 1] - h, b[:, 1], p], 1).float().cpu().numpy()
        self.seen[:, :size.shape[1]][size > 0] = self.t
        for i in range(n):
            c = self.chains[self.cid[i]]
            if d[i]:
                c["lives"] += 1
                self.stage[i], self.hold[i], self.life[i], self.anchor[i] = 0, 0, self.life[i] + 1, {}
            if self.pending[i] is not None and not self.settle(i, c, self.pending[i], ev, confirmed):
                self.pending[i] = None
            self.probes[i] = [x for x in self.probes[i] if self.settle(i, c, x, ev, confirmed)]
            for x in [x for x in self.stays[i] if x[2].done()]:
                self.stays[i].remove(x)
                if not x[2].cancelled() and x[2].result() == 1:
                    confirmed.append((i, self.t - x[1], self.stay, 300))
                    self.held += 1
            if d[i]:
                self.adv[i], self.adv_h[i], self.opt_left[i] = -1, -1, 0
            conds = c["conditions"]
            K = len(conds)
            if alive[i]:
                c["ticks"] += 1
                self.wait[i] -= 1
                fired = []
                nxt = self.nxt(c, self.stage[i])
                for k in range(self.stage[i], K):
                    q = conds[k]
                    if q["kind"] == "counter":
                        hit = bool(star[i]) if q["counter"] == "stars" else picks[i] >= q["gain"]
                    else:
                        j = col.get(q["text"], -1)
                        p = float(prob[i, j]) if j >= 0 and (q["kind"] == "frame" or self.age[i] > self.lag) else 0.0
                        if self.verify:
                            o = c["obj"][k]
                            if not d[i] and j >= 0 and (q["kind"] == "frame" or self.age[i] > self.lag) and p >= (thr[j] if np.isfinite(thr[j]) else self.band) and self.pending[i] is None and self.wait[i] <= 0 and self.lab.s2 is not None and k in nxt and self.t - self.seen[i, o] <= self.recent:
                                f = self.offer(i, patches, prev, frames, before, "verify", c, k)
                                self.pending[i], self.wait[i] = (int(self.cid[i]), k, self.t, f, self.life[i], self.cand[i]), self.cool
                            continue
                        self.hold[i, k] = self.hold[i, k] + 1 if j >= 0 and p >= thr[j] and not self.lab.suspended(q["text"]) else 0
                        hit = self.hold[i, k] >= self.need
                        if k == self.stage[i] and j >= 0 and self.band <= p < thr[j] and self.wait[i] <= 0:
                            self.offer(i, patches, prev, frames, before, "uncertain", c)
                            self.wait[i] = self.cool
                    if hit:
                        fired.append(k)
                if self.verify and self.probe and len(self.probes[i]) < 3 and self.wait[i] <= 0 and not d[i] and self.phi[i] >= 0.5 and self.lab.s2 is not None:
                    ks = [k for k in nxt if self.t - self.seen[i, c["obj"][k]] <= self.recent
                          and (conds[k]["kind"] == "frame" or self.age[i] > self.lag) and k not in [x[1] for x in self.probes[i] + [self.pending[i] or (0, -1)]]]
                    if ks:
                        ps = [float(prob[i, col[conds[k]["text"]]]) if prob is not None and conds[k]["text"] in col else 0.0 for k in ks]
                        low = [k for k in ks if c["reached"][k] == min(c["reached"][x] for x in ks)]
                        k = ks[int(np.argmax(ps))] if max(ps) >= self.band else low[self.rng.integers(len(low))]
                        f = self.offer(i, patches, prev, frames, before, "verify", c, k)
                        self.wait[i] = self.probe
                        self.probes[i].append((int(self.cid[i]), k, self.t, f, self.life[i], self.cand[i]))
                adv = self.advice.get(int(self.cid[i]), [])
                hk = -1
                if adv and prob is not None:
                    on = [k for k in range(min(K, len(adv))) if adv[k]["still"] and conds[k]["kind"] == "frame" and col.get(conds[k]["text"], -1) >= 0
                          and prob[i, col[conds[k]["text"]]] >= self.trig[col[conds[k]["text"]]] and (c["obj"][k] < 0 or self.t - self.seen[i, c["obj"][k]] <= self.recent)]
                    self.adv_t[i] = 0 if on else self.adv_t[i] + 1
                    self.adv_h[i] = max(on) if on else self.adv_h[i]
                    hk = self.adv_h[i] if self.adv_t[i] <= self.linger else -1
                if (self.opt or self.kick) and adv and not d[i] and self.phi[i] >= 0.5 and self.opt_left[i] <= 0 and (self.kicked[i] or self.rng.random() < self.opt):
                    k = self.holdstep(self.cid[i])[0]
                    if k >= 0:
                        self.opt_k[i], self.opt_left[i], self.opts = k, self.rng.integers(self.opt_len[0], self.opt_len[1] + 1), self.opts + 1
                self.kicked[i] = False
                self.adv[i] = hk if hk >= 0 else (self.opt_k[i] if self.opt_left[i] > 0 else -1)
                self.opt_left[i] = max(self.opt_left[i] - 1, 0)
                if self.stay and self.lab.s2 is not None and not d[i] and self.phi[i] >= 0.5 and len(self.stays[i]) < 2 and self.t - self.last_stay[i] >= max(self.probe, 5):
                    ks = [k for k in range(min(self.stage[i], K, len(adv))) if adv[k]["still"] and conds[k]["kind"] == "frame" and c["obj"][k] >= 0 and self.t - self.seen[i, c["obj"][k]] <= self.recent]
                    if ks:
                        self.stays[i].append((max(ks), self.t, self.offer(i, patches, prev, frames, before, "verify", c, max(ks))))
                        self.last_stay[i] = self.t
                if fired:
                    r[i] = sum(0.0 if k == K - 1 else min(2.0 * 2 ** k, self.top) for k in fired)
                    self.stage[i], ev[i] = max(fired) + 1, True
                    for k in fired:
                        c["reached"][k] += 1
                        if conds[k]["kind"] != "counter":
                            self.offer(i, patches, prev, frames, before, "paid", c, k)
                    if self.pending[i] is not None and self.pending[i][4] == self.life[i] and self.pending[i][1] < self.stage[i]:
                        self.pending[i][3].cancel()
                        self.pending[i] = None
                    for x in self.probes[i]:
                        if x[4] == self.life[i] and x[1] < self.stage[i]:
                            x[3].cancel()
                    self.probes[i] = [x for x in self.probes[i] if not x[3].cancelled()]
                if picks[i] > 0 or star[i]:
                    self.offer(i, patches, prev, frames, before, "event", c)
                elif self.rng.random() < self.base:
                    self.offer(i, patches, prev, frames, before, "random", c)
            goal[i] = c["goal"][min(self.stage[i], K - 1)]
            if d[i]:
                self.best[i] = {}
            nx = self.nxt(c, self.stage[i])
            objs = {int(c["obj"][k]) for k in nx if c["obj"][k] < len(spots)} if alive[i] and not d[i] else set()
            vs = {j: min(size[i, j] / self.ph, 1.0) for j in objs}
            for j, v in vs.items():
                if v >= 0.8 and j not in self.anchor[i]:
                    self.anchor[i][j] = (np.array(frames[i]), patches[i].half().cpu().numpy())
            if self.pot:
                v = max(vs.values(), default=0.0)
                r[i] += self.pw * (v - self.phi[i]) if alive[i] and not d[i] else 0.0
                self.phi[i] = v
                vs = {}
            for j, v in vs.items():
                b = self.best[i].get(j, 0.0)
                if v > b:
                    r[i] += self.pw * (v - b)
                    self.best[i][j] = v
            self.phi[i] = self.phi[i] if self.pot else max(vs.values(), default=0.0)
            r[i] += self.dwell * self.phi[i]
            if stars[i] >= 0:
                if 0 <= self.smax[i] < stars[i]:
                    self.taken[i] = self.taken[i] | {c["star"]}
                self.smax[i] = max(self.smax[i], int(stars[i]))
        out = r, ev, goal, self.stage.copy()
        return (*out, confirmed) if self.verify else out

    def settle(self, i, c, x, ev, confirmed):
        ci, k, tick, f, life, cand = x
        same = life == self.life[i]
        if ci != self.cid[i] or (same and k < self.stage[i]):
            f.cancel()
            return False
        if not f.done():
            return True
        pay = 0.0 if k == len(c["conditions"]) - 1 else min(2.0 * 2 ** k, self.top)
        if not f.cancelled() and f.result() == 1 and self.strong is not None and pay >= self.strong_min and c["conditions"][k]["kind"] == "frame" and cand is not None:
            g = self.sp.get(id(f))
            if g is None:
                q = c["conditions"][k]
                text = LOOK.format(game=self.lab.game, context=self.lab.context, what="The image shows one frame of the game screen.", about="of this frame", text=q["text"],
                                   ident=IDENT.format(obj=q["object"]) if q.get("object") else "")
                img = cand[1]
                if self.run is not None:
                    (self.run / "strong").mkdir(exist_ok=True)
                    img = self.run / "strong" / f"{self.t}_{i}_{k}.jpg"
                    Image.fromarray(np.ascontiguousarray(cand[1])).resize((640, 480), Image.NEAREST).save(img, quality=92)
                self.sp[id(f)] = (self.strong.ask(text, [img], key="strong", effort="medium"), text, img, 0)
                self.strong_n += 1
                return True
            g, text, img, tries = g
            if not g.done():
                return True
            try:
                a = g.result()
            except Exception:
                a = None
            if isinstance(a, dict) and a.get("true") is None and tries == 0:
                self.sp[id(f)] = (self.strong.ask(text, [img], key="strong", effort="medium"), text, img, 1)
                return True
            del self.sp[id(f)]
            ok = parse_look(a) == 1
            if not ok:
                self.strong_no += 1
                return False
        if not f.cancelled() and f.result() == 1:
            confirmed.append((i, self.t - tick, pay))
            c["reached"][k] += 1
            if same:
                if cand is not None and cand[0] >= 0:
                    self.anchor[i][cand[0]] = cand[1:]
                self.stage[i], ev[i] = max(self.stage[i], k + 1), True
        return False

    def nxt(self, c, stage):
        g = [k for k in range(stage, len(c["conditions"])) if c["conditions"][k]["kind"] != "counter" and c["obj"][k] >= 0]
        return [k for k in g if c["obj"][k] == c["obj"][g[0]]] + [k for k in g if c["obj"][k] != c["obj"][g[0]]][:self.ahead] if g else []

    def offer(self, i, patches, prev, frames, before, why, c, k=None):
        conds = tuple((q["text"], q["kind"]) for q in c["conditions"] if q["kind"] != "counter")
        if not conds:
            return
        b = before[i].copy() if before is not None and self.age[i] > self.lag else None
        args = (i, self.t, np.array(frames[i]), patches[i].half().cpu().numpy(), prev[i].half().cpu().numpy())
        if why == "verify":
            o = int(c["obj"][k])
            self.cand[i] = (o, args[2], args[3])
            if c["conditions"][k]["kind"] == "clip" and o in self.anchor[i]:
                b, args = self.anchor[i][o][0].copy(), args[:4] + (self.anchor[i][o][1],)
        if k is None:
            self.lab.offer(*args, why, conds, b)
        elif why == "verify":
            return self.lab.verify(*args[:2], (c["conditions"][k]["text"], c["conditions"][k]["kind"]), args[2], args[3].copy(), args[4].copy(), b, c["conditions"][k].get("object"))
        else:
            self.lab.audit(*args[:2], (c["conditions"][k]["text"], c["conditions"][k]["kind"]), *args[2:], b, c["conditions"][k].get("object"))

    def refit(self, block=True, **kw):
        if not block:
            threading.Thread(target=self.refit, kwargs=kw, daemon=True).start()
            return None
        if self.fitting:
            return None
        self.fitting = True
        try:
            try:
                self.detectors()
            except Exception as e:
                print(json.dumps({"detector_error": f"{type(e).__name__} {str(e)[:200]}"}), flush=True)
            texts, kinds = [], []
            for ci in np.unique(self.cid):
                for q in self.chains[ci]["conditions"]:
                    if q["kind"] != "counter" and q["text"] not in texts:
                        texts.append(q["text"])
                        kinds.append(q["kind"])
            for d in self.share:
                self.lab.load(d)
            cur, prev, lab, groups = self.lab.tensors(texts, self.dev)
            if len(lab) < 64 or not (lab == 1).any():
                return None
            v = fit_judge(cur, prev, lab, texts, kinds, groups, device=self.dev, **kw)
            del cur, prev
            j = Judge.load(v, self.dev)
            if self.run is not None:
                torch.save(v, self.run / "judge.pt")
            self.set(j)
            self.lab.hist.clear()
            return v["report"]
        finally:
            self.fitting = False

    def detectors(self, need=40, frames=150, f1=0.5, held=5, **kw):
        from couch.agent.spot import Spot, fit

        W = GRID[1] * 16
        with self.lab.lock:
            todo = [(k, o, list(o["rows"])) for k, o in self.lab.objs.items() if not o["fit"]]
        for name, o, rows in todo:
            y = np.array([r["box"] is not None for r in rows], bool)
            te = np.array([zlib.crc32(block(r["src"]).encode()) % 5 == 0 for r in rows], bool)
            o["report"] = rep = {"frames": len(rows), "boxes": int(y.sum()), "held_boxes": int(y[te].sum()), "f1": None}
            if y.sum() < need or len(rows) < frames or y[te].sum() < held:
                continue
            tr, te = np.flatnonzero(~te), np.flatnonzero(te)
            X, B = torch.from_numpy(np.stack([rows[i]["cur"] for i in tr])).to(self.dev), [rows[i]["box"] for i in tr]
            if self.flip is not None:
                X = torch.cat([X, self.flip(np.stack([unjpg(rows[i]["jpg"]) for i in tr]), self.dev).to(X.dtype)])
                B += [None if b is None else (W - b[2], b[1], W - b[0], b[3]) for b in B]
            v = fit(X, B, device=self.dev, **({"steps": int(np.clip(30 * len(X) // 64, 300, 3000))} | kw)) | {"text": name}
            del X
            sp = Spot(v, self.dev)
            p = torch.cat([sp(torch.from_numpy(np.stack([rows[i]["cur"] for i in te[a:a + 256]])).to(self.dev))[0] for a in range(0, len(te), 256)]).cpu().numpy()
            f, t = max((2 * ((p >= t) & y[te]).sum() / max((p >= t).sum() + y[te].sum(), 1), t) for t in np.linspace(0.05, 0.95, 19))
            rep |= {"f1": round(float(f), 3), "thr": round(float(t), 2)}
            print(json.dumps({"detector": name} | rep), flush=True)
            if f < f1:
                continue
            sp.thr = float(t)
            if self.lab.objects is not None:
                (self.lab.objects / o["slug"]).mkdir(parents=True, exist_ok=True)
                torch.save(v | {"thr": sp.thr, "report": rep}, self.lab.objects / o["slug"] / "head.pt")
            self.spots, self.names = self.spots + [sp], self.names + [name]
            o["fit"], self.ver = True, self.ver + 1

    def stats(self):
        judge, col, thr = self.head
        rows = []
        for ci in np.unique(self.cid):
            c = self.chains[ci]
            for k, q in enumerate(c["conditions"]):
                t, j = q["text"], col.get(q["text"], -1)
                h = self.lab.hist.get(t) or ()
                rows.append({"chain": int(ci), "k": k, "text": t[:48], "paid": int(c["reached"][k]), "audits": len(h), "prec": round(float(np.mean(h)), 2) if h else None,
                             "susp": self.lab.suspended(t), "pos": self.lab.positives(t), "thr": round(float(thr[j]), 3) if j >= 0 and np.isfinite(thr[j]) else None})
        objs = {k[:40]: {"boxes": self.lab.nbox(k), "frames": len(o["rows"]), "fit": o["fit"], "f1": (o["report"] or {}).get("f1")} for k, o in list(self.lab.objs.items())}
        return {"chains": len(self.chains), "stage_mean": round(float(self.stage.mean()), 2), "held": self.held, "advised": int((self.adv >= 0).sum()), "options": self.opts, "strong": [self.strong_n, self.strong_no], "conds": rows, "objects": objs} | self.lab.stats() | (self.s2.stats() if self.s2 is not None else {})

    def notes(self):
        c = self.chains[int(np.bincount(self.cid).argmax())]
        h = max(c["ticks"] / 36000, 1e-9)
        rows = []
        for k, q in enumerate(c["conditions"]):
            p = self.lab.precision(q["text"])
            rows.append(f"{k + 1}. {q['text']}: {c['reached'][k]} ({c['reached'][k] / h:.1f} per hour)" + (f", audited precision {p:.2f}" if p is not None else "") + (", suspended" if self.lab.suspended(q["text"]) else ""))
        return f"chain for {c['star']}: {c['lives']} lives in {c['ticks'] / 36000:.1f} env-hours; lives reaching each condition: " + "; ".join(rows) + "."

    def close(self):
        self.lab.close()
