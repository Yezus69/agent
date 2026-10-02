import io
import json
import os
import re
import threading
import time
import zlib
from collections import Counter, deque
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
          "reinforcement only from rewards it meets often: a reward it has never received teaches it nothing. You do not steer it; you write its reward for the NEXT "
          "THING THE GAME LETS IT EARN as an ordered CHAIN of conditions. An achievement is any change the game keeps once made (a star or other counted reward, a key, "
          "a switch pressed, a cannon or door opened, a boss beaten, an item kept); choose the one this agent can complete soonest given what it already has. "
          "Each condition is a fact visible on the screen that a small recogniser can check on the agent's own 320x240 frames. "
          "The agent is paid when a condition first holds in a life, more for later ones, and pays it all back when the life ends without the achievement; every life starts again at the first condition. Write 5-10 conditions "
          "so that each one first holds within about 10-20 s of play after the previous one: the learner meets a condition by trying things, so a step it cannot "
          "stumble on by chance teaches it nothing. If the achievement is in another area (another level, room or building), begin with the on-screen things the "
          "avatar must reach to get there (a door, stairs, a painting, a pipe, an entrance), each a frame condition with that thing as its object. The hard part of most achievements is one precise interaction with one object (standing on it, hitting it, grabbing "
          "it, entering it): spend most conditions there: the avatar right next to that object, the avatar on, touching, holding or right above it, and each visible "
          "change the interaction causes. Include every counter change the game gives on the way (a special pickup that adds several coins at once is a counter "
          "condition with that gain). After the interaction, include what makes the reward appear and the reward seen up close. Never use a condition that stays "
          "true through long stretches of ordinary play (being inside a level, a room or an area): it carries no progress. The first condition should be one that "
          "ordinary play already meets in many lives. No buttons, no stick directions, no routes or sequences of inputs: only what the screen shows. "
          "Kinds: \"frame\" = true of one frame (where the avatar is, what it stands on or next to, what the screen shows); \"clip\" = a change of one object since it was "
          "first seen clearly in this life, judged on frames spanning about the last 10 s (pushed lower, broken, opened, picked up; a change that takes a few seconds to show counts); \"counter\" = a counter rises by gain at once (one pickup). The LAST condition is "
          "the achievement itself as the screen shows it being earned: a counter rising (for a star: the star counter rises by 1) or a clip of the kept change (the key held up, the switch staying pressed, the cannon lid open, the boss gone). "
          "Name every object unambiguously (whose it is or where it is), so no condition can be true of a similar object elsewhere. For the precise interaction write BOTH kinds of step: the avatar's positions and poses that lead into it (on, above or holding the object: facts one frame shows, which the learner can reach by trying), and then each visible change it causes (a clip), which confirms it. Already earned: {taken}.{notes} "
          "Reply only JSON: {{\"star\": \"<the achievement's name as the game lists it; when the game gives several rewards of one area the same caption, add what earns this one>\", \"where\": \"<course, room or area>\", \"conditions\": [{{\"text\": \"<at most 15 words>\", \"kind\": "
          "\"frame\" or \"clip\" or \"counter\", \"counter\": \"coins\" or \"stars\" or null, \"gain\": <int or null>}}], \"kept\": \"<one frame fact that stays true of the screen for as long as the "
          "game holds this achievement and is false before (the switch sits flat in its base, the door stands open, the cannon lid lies open), at most 15 words; null if nothing on screen shows it>\", "
          "\"forget\": [<names from the earned list that the game shows it does NOT hold, judging from the outcome of the last chain; usually empty>], \"why\": \"<at most 25 words>\"}}")
RULE = ("Every object in a statement means that object of the objective above, not a similar object elsewhere (another post, platform, door or enemy). A statement "
        "about a change is true only if that object itself changed between EARLIER and NOW; a different view of it because the camera or the avatar moved, or a different "
        "moving object, makes it false. Judge a change in size or height against fixed things right beside the object (ground, fence, wall, "
        "other fixed objects), never by its size on screen: the camera may be nearer or farther in the two frames.")
SHEET = ("{game}\n\n{context}You label frames of this agent's own play. The image shows {n} numbered samples of the game screen, one per row, the number at the top left of each row.{pair} For EVERY sample decide whether "
         "each statement below is true: true, false, or null when the image does not let you tell. True only when the image clearly shows it. " + RULE + "\n{statements}\n"
         "Reply only JSON: a list of {n} objects {{\"sample\": <1-{n}>, \"answers\": [<{m} values, each true, false or null, in statement order>]}}.")
IDENT = " The object in this statement is {obj}: first find {obj} itself in NOW; if only a similar object is there, the statement is false."
PAIR = " Each row shows the frame 2 s EARLIER on the left and the frame NOW on the right; a statement is about NOW unless it describes a change."
STRIP = ("The image shows four frames of the game screen, left to right: EARLIER (the moment the previous step was reached, else the first clear view of the object in this life), then about 6 s ago, "
         "about 3 s ago, and NOW. A statement about a change is about EARLIER to NOW; the middle frames show how it happened.")
LOOK = ("{game}\n\n{context}You label frames of this agent's own play. {what} Is this statement true {about}? \"{text}\" " + RULE + "{ident} Look at the whole image carefully; true only if it clearly holds. Reply only JSON: "
        "{{\"why\": \"<at most 15 words: what the image shows about the statement>\", \"true\": true only if that description states the statement exactly, "
        "false otherwise, or null (the image does not let you tell)}}")
VISIBLE = "{obj} is visible in NOW (the object itself in the scene, not a HUD icon)"
OBJECTS = (" System 1 has detectors for these objects: {names}. Give every condition an \"object\": the one thing visible on the screen that the avatar must "
           "get close to or reach for that condition to hold: its name copied exactly from that list when it is there, otherwise a new name of at most 8 words "
           "for that thing (System 1 learns to detect it from your boxes of its own frames), or null when no single object matters.")
ATTACH = ("A game-playing agent's reward is this ordered chain of conditions: {conds}. Its System 1 has detectors for these objects: {names}. For each condition, "
          "which one thing visible on the screen must the avatar get close to or reach for it to hold? Reply only JSON: {{\"objects\": [one entry per condition, "
          "in order: a name copied exactly from the list, or a new name of at most 8 words for a thing not in the list (System 1 learns to detect it), or null]}}")
BOX = ("{game}\n\nThis is one 640x480 frame of this agent's own play. Answer JSON only: {{\"box\": [x1, y1, x2, y2] or null, \"n\": <int>}}. box = the bounding "
       "box, in pixels of this image, of the \"{name}\" that is nearest to the avatar (the character the player controls); pick the largest one on screen if unsure; "
       "never the icon in the HUD; null if none is visible. n = how many are visible. Be strict: only the object itself.")
NAME = ("{game}\n\nThe image shows the game screen 2 s EARLIER (left) and NOW (right) of this agent's own play. Its {counter} counter just rose; it was working toward "
        "{star}. Which reward did it actually just earn? Reply only JSON: {{\"star\": \"<that reward's name as the game lists it; when several rewards of that area share a caption, add what earns this one>\", "
        "\"where\": \"<the course or area it belongs to>\", \"sure\": true only if the frames show which one it is, false otherwise}}")
KEPT = ("{game}\n\nThe image shows {n} frames of this agent's own play, left to right, one every {step} s. Each statement below is about one exact thing of the game (the one named, "
        "where it is), not a similar thing elsewhere; a similar thing elsewhere does not count. For each statement, if the frames clearly show that exact thing, say whether the statement "
        "holds NOW: {facts}. Reply only JSON: {{\"holds\": [<one entry per statement in order: true, false, or null when the frames do not show that exact thing or do not let you tell>]}}")
FLIP = ("{game}\n\nThe image shows {n} frames of this agent's own play, left to right: EARLIER (a moment before the agent reached its latest step), then the last frames up to NOW, one every "
        "{step} s. The statement below is about one exact thing of the game (the one named, where it is), not a similar thing elsewhere. Statement: {fact}. Reply only JSON: {{\"earlier\": true or "
        "false (did the statement hold at EARLIER), or null when EARLIER does not show that exact thing; \"now\": true or false (does it hold NOW), or null when NOW does not show it}}")
PROGRESS = ("{game}\n\nThe image shows {n} frames of this agent's own play, left to right, one every {step} s, ending just before the avatar entered a level or area. "
            "If any frame shows the game's own list of that level's rewards marking which are already earned, read it. Reply only JSON: {{\"shown\": true or false, "
            "\"level\": \"<the level's name as listed, or null>\", \"earned\": [<names of the rewards marked as already earned, exactly as the game lists them>], "
            "\"unearned\": [<names of the rewards listed but not yet earned>]}}; with shown false leave both lists empty.")
EMBED, LM, DINO = {}, {}, {}


def say(**row):
    try:
        print(json.dumps(row), flush=True)
    except OSError:
        pass


def norm(s):
    return " ".join(re.sub(r"[^a-z0-9() ]+", " ", re.sub(r"['\u2019]", "", str(s).lower())).split())


def scoped(name, where):
    name, where = " ".join(str(name).split())[:80], " ".join(str(where or "").split())[:60]
    return f"{name} ({where})" if where and norm(where) not in norm(name) else name


def same(a, b):
    a, b = norm(a), norm(b)
    (ba, sa), (bb, sb) = (x.rsplit(" (", 1) if x.endswith(")") and " (" in x else (x, "") for x in (a, b))
    return a == b or (ba == bb and (not sa or not sb or sa == sb))


def within(name, names):
    return any(same(name, t) for t in names)


def clash(name, names):
    return any(same(name, t) and (("(" in t) == ("(" in name)) for t in names)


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


def terminal(q):
    return q["kind"] == "clip" or (q["kind"] == "counter" and q["counter"] == "stars")


def repair(a, names=(), most=16):
    if not isinstance(a, dict):
        return None
    out, seen, last = [], set(), None
    for c in a.get("conditions") if isinstance(a.get("conditions"), list) else []:
        text = " ".join(str(c.get("text") or "").split()[:20]) if isinstance(c, dict) else ""
        if not text or c.get("kind") not in KINDS or text.lower() in seen:
            continue
        if c["kind"] == "counter":
            if c.get("counter") == "stars":
                last = dict(STAR, text=text, object=obj(c, names))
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
    if last is None and out and out[-1]["kind"] == "clip":
        last = out.pop()
    if not out and last is None:
        return None
    out = out[:most - 1] + [last or dict(STAR, object=None)]
    forget = [" ".join(x.split())[:80] for x in a.get("forget", []) if isinstance(x, str) and x.strip()] if isinstance(a.get("forget"), list) else []
    kept = " ".join(str(a.get("kept")).split()[:20]) if isinstance(a.get("kept"), str) and a["kept"].strip() and a["kept"].strip().lower() != "null" else None
    return {"star": str(a.get("star") or "?")[:80], "where": str(a.get("where") or "")[:80], "conditions": out, "why": str(a.get("why") or "")[:300], "forget": forget[:8], "kept": kept}


def ask_author(s2, brief, taken, notes="", counters=("coins", "stars", "lives", "health"), effort="high", keep=None, objects=(), films=None):
    text = AUTHOR.format(brief=brief, counters=", ".join(counters), taken=", ".join(taken) if taken else "none", notes=f" Outcome of the last chain: {notes}" if notes else "")
    text += OBJECTS.format(names=json.dumps(list(objects)))
    if keep:
        text += (f" REVISION: keep the objective {json.dumps(keep)} and revise its chain only. Keep the exact text of every condition the agent reaches (its "
                 "recogniser keeps what it learned); where the count of lives drops sharply from one condition to the next, insert smaller steps it can stumble on; "
                 "drop conditions that never pay after many lives.")
    if films is not None:
        text += (" The image shows the agent's own play: one row per life among those that got furthest, 8 frames left to right from the moment it "
                 "reached its furthest condition through about the next minute. Look at what happens there and write the chain so that every step after it "
                 "is something this play can reach and the screen confirms.")
    return s2.ask(text, [films] if films is not None else [], key="revise" if keep else "author", effort=effort)


def films(episodes, rows=6, recent=60, span=600):
    best = []
    for f in sorted(Path(episodes).glob("e*_*.npz"), key=lambda f: f.stat().st_mtime)[-recent:]:
        try:
            with np.load(f) as z:
                k = np.array([int(m.group(1)) if (m := re.search(r"k(\d+)$", str(t))) else -1 for t in z["target"]])
                if len(k) and k.max() > 0:
                    a = int(np.argmax(k == k.max()))
                    pick = np.linspace(a, min(a + span // 10, len(k) - 1), 8).astype(int)
                    best.append((int(k.max()), f.stat().st_mtime, [z["jpg"][z["off"][j]:z["off"][j + 1]].tobytes() for j in pick]))
        except Exception:
            continue
    best = sorted(best, key=lambda x: (x[0], x[1]), reverse=True)[:rows]
    if not best:
        return None
    ims = [[Image.open(io.BytesIO(b)).convert("RGB").resize((160, 120)) for b in row[2]] for row in best]
    sheet = Image.new("RGB", (8 * 160, len(ims) * 120))
    for r, row in enumerate(ims):
        for c, im in enumerate(row):
            sheet.paste(im, (c * 160, r * 120))
    return np.asarray(sheet)


def attach(s2, c, names, timeout=300, keep=False):
    conds = [q["text"] + (f" (object: {q['object']})" if keep and q.get("object") else "") for q in c["conditions"]]
    a = s2.ask(ATTACH.format(names=json.dumps(list(names)), conds=json.dumps(conds)), key="attach", effort="medium").result(timeout)
    got = a.get("objects") if isinstance(a, dict) else None
    if isinstance(got, list) and len(got) == len(c["conditions"]):
        for q, o in zip(c["conditions"], got):
            o = obj(o, names)
            if not keep or (o in names and q.get("object") and q["object"] not in names):
                q["object"] = o
    return c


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


def strip(frames, labels):
    h, w = frames[0].shape[:2]
    img = Image.new("RGB", (len(frames) * w, h + 14))
    d = ImageDraw.Draw(img)
    for k, (f, label) in enumerate(zip(frames, labels)):
        img.paste(Image.fromarray(f), (k * w, 14))
        d.text((k * w + 4, 1), label, fill=(255, 255, 0))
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


def parse_names(a, key):
    v = a.get(key) if isinstance(a, dict) else None
    return [" ".join(x.split())[:80] for x in v if isinstance(x, str) and x.strip()] if isinstance(v, list) else []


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
    def __init__(self, s2=None, path=None, game="", cap=3000, rate=40, per=4, wait=60.0, every=180.0, queue=128, inflight=24, focus=0.7, seed=0, objects=None, boxes=0.5, ocap=3000, device=None, compact=True, vis=8):
        self.s2, self.game, self.cap, self.rate, self.per, self.wait, self.every, self.inflight, self.vis = s2, game, cap, rate, per, wait, every, inflight, vis
        self.live = set()
        self.device, self.compact = device or ("cuda" if torch.cuda.is_available() else "cpu"), compact
        self.path, self.objects, self.boxes, self.ocap = Path(path) if path else None, Path(objects) if objects else None, boxes, ocap
        self.q, self.bq, self.objs = {w: deque(maxlen=2 * queue if w == "random" else queue) for w in WHY}, deque(maxlen=2 * queue), {}
        self.focus, self.rng, self.banks, self.seen = focus, np.random.default_rng([seed, 43]), {}, set()
        self.audits, self.looks, self.jobs, self.sent = deque(maxlen=64), deque(maxlen=4 * queue), [], deque()
        self.verifies = deque()
        self.store, self.hist, self.conf, self.kinds = [], {}, {}, {}
        self.calls = {"sheet": 0, "look": 0, "audit": 0, "verify": 0, "box": 0, "failed": 0, "nulls": 0}
        self.lock, self.saving, self.last, self.flush, self.alive = threading.Lock(), threading.RLock(), time.time(), False, s2 is not None
        self.live_objs, self.disk = None, {}
        if self.path is not None and self.path.exists():
            self.load(self.path)
        if self.objects is not None and self.objects.exists():
            self.load_objects()
        if self.alive:
            threading.Thread(target=self.loop, daemon=True).start()

    def offer(self, i, tick, frame, cur, prev, why, conds, before=None, src=None, ctx=""):
        s = {"now": frame, "before": before, "cur": cur, "prev": prev, "why": why, "conds": tuple(conds), "ctx": ctx, "src": src or f"env{i}:{tick}", "t": time.time(), "lab": {}, "wait": 0, "f": pooled(cur)}
        with self.lock:
            self.q[why].append(s)

    def want(self, name, texts=(), pinned=True):
        with self.lock:
            o = self.objs.setdefault(name, {"slug": slug(name), "rows": [], "texts": set(), "fit": False, "report": None, "nulls": 0, "calls": 0, "pinned": False})
            o["texts"] |= set(texts)
            o["pinned"] = o["pinned"] or pinned

    def pending(self):
        return [k for k, o in self.objs.items() if not o["fit"] and (self.live_objs is None or k in self.live_objs or o.get("pinned"))]

    def nbox(self, name):
        return len(self.banks.get(("box", name), ()))

    def audit(self, i, tick, cond, frame, cur, prev, before=None, obj=None, ctx=""):
        with self.lock:
            self.audits.append({"now": frame, "before": before, "cur": cur, "prev": prev, "why": "paid", "conds": (tuple(cond),), "ctx": ctx, "src": f"env{i}:{tick}", "t": time.time(), "lab": {}, "wait": 0, "obj": obj})

    def verify(self, i, tick, cond, frame, cur, prev, before=None, obj=None, hold=False, seq=None, ctx=""):
        f = Future()
        with self.lock:
            self.verifies.append({"now": frame, "before": before, "cur": cur, "prev": prev, "why": "verify", "conds": (tuple(cond),), "ctx": ctx, "src": f"env{i}:{tick}", "t": time.time(), "lab": {}, "wait": 0, "fut": f, "obj": obj, "hold": hold, "seq": seq})
            while len(self.verifies) > 2 * self.inflight:
                self.verifies.popleft()["fut"].cancel()
        return f

    def decide(self, s, ok):
        t = next(iter(s["lab"]))
        s["lab"] = {t: int(ok)}
        self.hist.setdefault(t, deque(maxlen=20)).append(int(ok))
        self.commit(s)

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
                say(labeller_error=f"{type(e).__name__} {str(e)[:200]}")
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
            todo = [k for k in self.pending() if any(nm == k for _, nm in self.bq)] if sum(t == "box" for _, t in self.sent) < self.boxes * self.rate else []
            if todo:
                w = np.array([1.0 / (1 + self.objs[k]["nulls"]) for k in todo])
                return self.box(todo[int(self.rng.choice(len(todo), p=w / w.sum()))])
            head = next((q[0] for q in self.q.values() if q), None)
            if head is None:
                return None
            same = lambda s: s["conds"] == head["conds"] and s["ctx"] == head["ctx"]
            batch = [s for q in self.q.values() for s in q if same(s)][:self.per]
            known = [t for t, _ in head["conds"] if t in self.banks]
            if head["why"] == "random" and known and self.rng.random() < self.focus:
                t = min(known, key=lambda t: len(self.banks[t]))
                cand = [s for s in self.q["random"] if same(s)]
                batch = [cand[k] for k in np.argsort(-(np.stack([s["f"] for s in cand]) @ self.banks[t].T).max(1))[:self.per]]
            if len(batch) < self.per and not self.flush and now - min(s["t"] for s in batch) < self.wait:
                return None
            for w, q in self.q.items():
                keep = [s for s in q if all(s is not b for b in batch)]
                q.clear()
                q.extend(keep)
            vis = sorted(self.pending(), key=lambda k: self.objs[k]["calls"])[:self.vis]
            for k in vis:
                self.objs[k]["calls"] += 1
        conds = head["conds"]
        pair = any(k == "clip" for _, k in conds)
        lines = [f"{k + 1}. {t}" + (" (a change from EARLIER to NOW)" if kd == "clip" else "") for k, (t, kd) in enumerate(conds)]
        lines += [f"{len(conds) + k + 1}. {VISIBLE.format(obj=name)}" for k, name in enumerate(vis)]
        self.calls["sheet"] += 1
        return self.s2.ask(SHEET.format(game=self.game, context=head["ctx"], n=len(batch), pair=PAIR if pair else "", statements="\n".join(lines), m=len(lines)), [board([(s["now"], s["before"]) for s in batch], pair)], key="sheet"), "sheet", (batch, vis)

    def look(self, s, text, kind, tag):
        pair = kind == "clip"
        seq = pair and s.get("seq") is not None
        what = STRIP if seq else "The image shows an EARLIER frame (left) and the frame NOW (right) of the game screen." if pair else "The image shows one frame of the game screen."
        self.calls[tag] += 1
        img = s["seq"] if seq else board([(s["now"], s["before"])], True) if pair else s["now"]
        return self.s2.ask(LOOK.format(game=self.game, context=s["ctx"], what=what, about="of the change from EARLIER to NOW" if pair else "of this frame", text=text,
                                        ident=IDENT.format(obj=s["obj"]) if s.get("obj") else ""), [img], key=tag), tag, (s, text)

    def box(self, name):
        cand = [k for k, (_, nm) in enumerate(self.bq) if nm == name]
        bank = self.banks.get(("box", name))
        k = cand[int((np.stack([self.bq[j][0]["f"] for j in cand]) @ bank.T).max(1).argmax())] if bank is not None and self.rng.random() < self.focus else cand[0]
        s = self.bq[k][0]
        del self.bq[k]
        self.calls["box"] += 1
        return self.s2.ask(BOX.format(game=self.game, name=name), [s["now"]], key="box"), "box", (s, name)

    def row(self, name, s, b):
        o = self.objs[name]
        rows = o["rows"]
        rows.append({"box": b, "src": s["src"], "jpg": s["jpg"] if "jpg" in s else jpg(s["now"]), "saved": False})
        if len(rows) > self.ocap:
            del rows[next((k for k, r in enumerate(rows) if r["box"] is None), 0)]
        if b is None:
            self.calls["nulls"] += 1
        else:
            self.grow(("box", name), s["f"])

    def finish(self, f, tag, x):
        try:
            a = f.result()
        except Exception:
            a = None
        self.calls["failed"] += a is None
        if tag == "box":
            s, name = x
            b = parse_box(a)
            with self.lock:
                o = self.objs[name]
                if b is not False:
                    o["nulls"] = 0 if b is not None else o["nulls"] + 1
                    self.row(name, s, b)
            return
        if tag == "sheet":
            batch, vis = x
            conds = batch[0]["conds"]
            for s, ans in zip(batch, parse_sheet(a, len(batch), len(conds) + len(vis))):
                if ans is None:
                    continue
                for (t, kd), v in zip(conds, ans):
                    s["lab"][t] = v
                    if v == 1:
                        s["wait"] += 1
                        self.looks.append((s, t, kd))
                with self.lock:
                    for name, v in zip(vis, ans[len(conds):]):
                        if name not in self.objs or self.objs[name]["fit"]:
                            continue
                        if v == 1:
                            self.bq.append((s, name))
                        elif v == 0:
                            self.row(name, s, None)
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
            f = s["fut"]
            try:
                if v >= 0:
                    s["lab"] = {t: v}
                    if v == 1 and s["hold"]:
                        f.sample = s
                    else:
                        self.commit(s)
            finally:
                if f.set_running_or_notify_cancel():
                    f.set_result(v)
        elif v >= 0:
            self.hist.setdefault(t, deque(maxlen=20)).append(v)
            s["lab"] = {t: v}
            self.commit(s)

    def commit(self, s):
        row = {"cur": s["cur"], "prev": s["prev"], "lab": dict(s["lab"]), "why": s["why"], "ctx": s.get("ctx", ""), "src": s["src"], "jpg": jpg(s["now"]), "bjpg": jpg(s["before"]), "saved": False}
        with self.lock:
            self.kinds |= dict(s["conds"])
            self.store.append(row)
            for t, v in row["lab"].items():
                if v == 1:
                    self.grow(t, pooled(row["cur"]))
            self.evict()

    def grow(self, t, f, most=4000):
        b = self.banks.get(t)
        self.banks[t] = f[None] if b is None else np.vstack([b[1 - most:] if len(b) >= most else b, f[None]])

    def evict(self):
        while len(self.store) > self.cap:
            saved = [k for k, x in enumerate(self.store) if x["saved"]]
            if not saved:
                if self.path is not None:
                    self.dump(*self.unsaved())
                saved = list(range(len(self.store)))
            pos = [1 in self.store[k]["lab"].values() for k in saved]
            dead = next((k for k in saved if self.live and not any(t in self.live for t in self.store[k]["lab"])), None)
            victim = dead if dead is not None else saved[next(j for j, p in enumerate(pos) if p == (sum(pos) > len(pos) // 2))]
            del self.store[victim]

    def save(self):
        self.last = time.time()
        self.write()

    def write(self):
        with self.lock:
            new, objs = self.unsaved()
        self.dump(new, objs)

    def unsaved(self):
        new = [s for s in self.store if not s["saved"]]
        objs = {k: [r for r in o["rows"] if not r["saved"]] for k, o in self.objs.items()}
        for s in new + [r for v in objs.values() for r in v]:
            s["saved"] = True
        return new, objs

    def dump(self, new, objs):
        with self.saving:
            self.dump_(new, objs)

    def dump_(self, new, objs):
        if new and self.path is not None:
            self.part(self.path, **({} if self.compact else {"cur": np.stack([s["cur"] for s in new]), "prev": np.stack([s["prev"] for s in new])}), lab=np.array([json.dumps(s["lab"]) for s in new]),
                      why=np.array([s["why"] for s in new]), ctx=np.array([s["ctx"] for s in new]), src=np.array([s["src"] for s in new]), kinds=np.array(json.dumps(self.kinds)),
                      **pack([s["jpg"] for s in new]), **pack([s["bjpg"] for s in new], "bjpg", "boff"))
        for k, rows in objs.items():
            if rows and self.objects is not None:
                self.part(self.objects / self.objs[k]["slug"], name=np.array(k), src=np.array([r["src"] for r in rows]),
                          box=np.array([r["box"] or (np.nan,) * 4 for r in rows], np.float32), **pack([r["jpg"] for r in rows]))

    def part(self, d, **arrays):
        d.mkdir(parents=True, exist_ok=True)
        have = sorted(d.glob("part_*.npz"))
        out = d / f"part_{1 + max((int(f.stem[5:]) for f in have), default=-1):05d}.npz"
        tmp = out.with_suffix(".tmp")
        with open(tmp, "wb") as fh:
            np.savez(fh, **arrays)
        os.replace(tmp, out)
        self.seen.add(str(out.resolve()))
        rows = self.disk.setdefault(str(d), {})
        rows[str(out)] = len(arrays["src"])
        for f in have:
            if str(f) not in rows:
                try:
                    with np.load(f) as z:
                        rows[str(f)] = len(z["src"])
                except Exception:
                    rows[str(f)] = 0
        keep = 4 * (self.cap if d == self.path else self.ocap)
        for f in have:
            if sum(rows.values()) - rows.get(str(f), 0) < keep:
                break
            try:
                f.unlink(missing_ok=True)
                rows.pop(str(f), None)
                self.seen.discard(str(f.resolve()))
            except OSError:
                pass

    def load_objects(self):
        for f in sorted(self.objects.glob("*/part_*.npz")):
            z = np.load(f)
            name, box, src, j, o = str(z["name"]), z["box"], z["src"], z["jpg"], z["off"]
            self.want(name, pinned=False)
            with self.lock:
                rows = self.objs[name]["rows"]
                for k in range(len(src)):
                    b = None if np.isnan(box[k]).any() else tuple(box[k].tolist())
                    rows.append({"box": b, "src": str(src[k]), "jpg": j[o[k]:o[k + 1]].tobytes(), "saved": True})
                del rows[:max(0, len(rows) - self.ocap)]

    def retire(self, name, keep=200):
        o = self.objs[name]
        with self.lock:
            del o["rows"][:max(0, len(o["rows"]) - keep)]
            for r in o["rows"]:
                r["saved"] = False
            o["retired"] = True
        if self.objects is not None:
            with self.saving:
                d = self.objects / o["slug"]
                for f in d.glob("part_*.npz"):
                    try:
                        f.unlink()
                    except OSError:
                        pass
                self.disk.pop(str(d), None)

    def rows_x(self, rows, device):
        feats = patches([r["jpg"] for r in rows], device)
        return torch.from_numpy(np.stack(feats)).to(device)

    def load(self, path):
        p = Path(path)
        for f in sorted(p.glob("part_*.npz")) if p.is_dir() else [p]:
            if str(f.resolve()) in self.seen:
                continue
            self.seen.add(str(f.resolve()))
            z = np.load(f)
            lab, why, src, j, o, bj, bo = (z[k] for k in ("lab", "why", "src", "jpg", "off", "bjpg", "boff"))
            ctx = z["ctx"] if "ctx" in z.files else np.array([""] * len(src))
            if "cur" in z.files:
                cur, prev = [x.copy() for x in z["cur"]], [x.copy() for x in z["prev"]]
            else:
                cur = patches([j[o[k]:o[k + 1]].tobytes() for k in range(len(src))], self.device)
                prev = patches([bj[bo[k]:bo[k + 1]].tobytes() for k in range(len(src))], self.device, cur)
            with self.lock:
                self.kinds |= json.loads(str(z["kinds"]))
                self.store.extend({"cur": cur[k], "prev": prev[k], "lab": json.loads(str(lab[k])), "why": str(why[k]), "ctx": str(ctx[k]), "src": str(src[k]), "jpg": j[o[k]:o[k + 1]].tobytes(),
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
        return {"labelled": len(self.store), "negatives": sum(1 not in s["lab"].values() for s in self.store), "queued": {w: len(q) for w, q in self.q.items()} | {"looks": len(self.looks), "audits": len(self.audits), "verifies": len(self.verifies), "boxes": len(self.bq)}, "inflight": len(self.jobs), "calls": dict(self.calls)}

    def close(self):
        self.alive = False
        if self.path is not None:
            self.save()


class Chain:
    def __init__(self, n, s2=None, brief="", run=None, chain=None, judge=None, stores=(), taken=(), share=(), device="cuda", rate=40, base=1 / 30, hold=3, lag=20, band=0.3, cool=50, top=32.0, seed=0, embedder=embed,
                 objects=(), pw=2.0, ph=48.0, gamma=1.0, boxes=0.5, flip=mirror, compact=True, verify=False, recent=100, probe=0, warm=False, ahead=0, strong=None, strong_min=32.0, stall=48.0, earn=100.0, keep_strong=500, most=16):
        self.n, self.s2, self.brief, self.dev, self.run = n, s2, brief, torch.device(device), Path(run) if run else None
        self.base, self.need, self.lag, self.band, self.cool, self.top, self.embedder = base, hold, lag, band, cool, top, embedder
        self.verify, self.pending, self.recent, self.seen, self.probe = verify, [None] * n, recent, np.full((n, 0), -10 ** 9), probe
        self.life, self.anchor, self.cand, self.probes = np.zeros(n, int), [{} for _ in range(n)], [None] * n, [[] for _ in range(n)]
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
                self.lab.objs[k]["fit"], self.lab.objs[k]["rows"] = True, []
        self.phi, self.bank, self.debt, self.near, self.paid = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), [set() for _ in range(n)]
        for p in stores:
            self.lab.load(p)
        envs, self.by = None, {}
        if not taken and self.run is not None and (self.run / "taken.json").exists():
            t = json.loads((self.run / "taken.json").read_text())
            envs = [list(x) for x in t["envs"]] if "envs" in t else [list(t["taken"])] * n
            if len(envs) != n:
                common = Counter(tuple(x) for x in envs).most_common(1)[0][0]
                envs = [list(common)] * n
            self.by = {k: v for k, v in t.get("by", {}).items()} | {k: "stars" for x in envs for k in x if k not in t.get("by", {})}
        self.taken = envs or [list(taken)] * n
        self.chains, self.asks, key = [], {}, Counter(frozenset(t) for t in self.taken).most_common(1)[0][0]
        chain = json.loads(Path(chain).read_text()) if isinstance(chain, (str, Path)) else chain
        if chain is None and self.run is not None and (self.run / "chains.jsonl").exists():
            old = [json.loads(x) for x in (self.run / "chains.jsonl").read_text().splitlines() if x.strip()]
            chain = next((c for c in reversed(old) if frozenset(c.get("taken", ())) == key), old[-1] if old else None)
            key = frozenset(chain.get("taken", key)) if chain else key
        if chain is not None:
            chain = repair(chain, self.known(), most) or chain
        chain = chain or (author(s2, brief, sorted(key), objects=self.known()) if s2 is not None else None)
        if chain is None:
            raise RuntimeError("System 2 wrote no chain")
        if s2 is not None and (not any("object" in q for q in chain["conditions"]) or (self.names and any(q.get("object") and q["object"] not in self.names for q in chain["conditions"]))):
            chain = attach(s2, chain, self.known(), keep=any("object" in q for q in chain["conditions"]))
            if self.run is not None:
                self.run.mkdir(parents=True, exist_ok=True)
                (self.run / "chain_objects.json").write_text(json.dumps(chain, indent=1))
        self.ahead, self.stall, self.earn = ahead, int(stall * 36000), earn
        self.strong, self.strong_min, self.strong_n, self.strong_no, self.strong_null = strong, strong_min, 0, 0, 0
        self.strong_files = deque(maxlen=max(keep_strong, 1))
        self.past, self.follow, self.last_hit = [deque(maxlen=30) for _ in range(n)], 100, np.full((n, 0), -10 ** 9)
        self.last_fire, self.fired, self.born, self.fresh = np.full((n, most), -10 ** 9), [{} for _ in range(n)], np.zeros(n, int), np.ones(n, bool)
        self.cid, self.stage, self.age, self.wait, self.hold = np.zeros(n, int), np.zeros(n, int), np.zeros(n, int), np.zeros(n, int), np.zeros((n, most), int)
        self.asks[key] = self.add(chain, key)
        self.smax, self.naming, self.reads, self.lost = np.full(n, -1), [], [], 0
        self.kept, self.checks, self.checked, self.recheck, self.votes, self.admitted, self.kfalse, self.kdue, self.visit, self.vborn = {}, [], np.zeros(n, int), 6000, {}, set(), {}, [[] for _ in range(n)], np.zeros(n, int), np.zeros(n, int)
        self.first = [{} for _ in range(n)]
        if self.run is not None and (self.run / "taken.json").exists():
            t = json.loads((self.run / "taken.json").read_text())
            self.kept, self.admitted = dict(t.get("kept", {})), set(t.get("admitted", []))
        self.rev = None
        self.ring, self.frames, self.t, self.head, self.fitting = None, [None] * (lag + 1), 0, (None, {}, np.zeros(0), np.zeros(0)), False
        if judge:
            self.set(Judge.load(judge, self.dev))

    def key(self, i):
        return frozenset(self.taken[i])

    def add(self, c, key):
        used = {q["text"]: q.get("object") for j in set(self.cid.tolist()) for q in self.chains[j]["conditions"]} if self.chains else {}
        for q in c["conditions"]:
            if q["kind"] != "counter" and q["text"] in used and used[q["text"]] != q.get("object") and q.get("object"):
                q["text"] = f"{q['text']} ({q['object']})"[:120]
        c = {k: c[k] for k in ("star", "where", "conditions", "why")} | {"key": key, "goal": self.embedder([q["text"] for q in c["conditions"]]), "lives": 0, "ticks": 0, "reached": np.zeros(len(c["conditions"]), int),
                                                                         "obj": self.index(c["conditions"]), "best": 0, "best_tick": 0, "rises": 0, "forget": list(c.get("forget", ())), "kept": c.get("kept")}
        c["context"] = f"The agent's objective is {json.dumps(c['star'])} in {c['where']}; its steps: " + "; ".join(q["text"] + (f" (object: {q['object']})" if q.get("object") else "") for q in c["conditions"]) + ". "
        for o in dict.fromkeys(q.get("object") for q in c["conditions"]):
            if o and o not in self.names:
                self.lab.want(o, [q["text"] for q in c["conditions"] if q.get("object") == o and q["kind"] != "counter"], pinned=False)
        self.chains.append(c)
        k = len(self.chains) - 1
        if len(c["conditions"]) > self.hold.shape[1]:
            self.hold = np.concatenate([self.hold, np.zeros((self.n, len(c["conditions"]) - self.hold.shape[1]), int)], 1)
            self.last_fire = np.concatenate([self.last_fire, np.full((self.n, len(c["conditions"]) - self.last_fire.shape[1]), -10 ** 9)], 1)
        if self.run is not None:
            try:
                self.run.mkdir(parents=True, exist_ok=True)
                with open(self.run / "chains.jsonl", "a") as fh:
                    fh.write(json.dumps({q: c[q] for q in ("star", "where", "conditions", "why")} | {"taken": sorted(key), "index": k}) + "\n")
            except OSError as e:
                say(chains_error=str(e)[:200])
        self.alive_chains(set(self.cid.tolist()) | {k})
        return k

    def alive_chains(self, ids):
        self.lab.live = {q["text"] for j in ids for q in self.chains[j]["conditions"] if q["kind"] != "counter"}
        self.lab.live_objs = {q["object"] for j in ids for q in self.chains[j]["conditions"] if q.get("object")}
        for k, o in list(self.lab.objs.items()):
            if k not in self.lab.live_objs and not o["fit"] and not o.get("retired") and not o.get("pinned"):
                self.lab.retire(k)
            elif k in self.lab.live_objs:
                o["retired"] = False

    def index(self, conds):
        new = list(dict.fromkeys(q["object"] for q in conds if q.get("object") and q["object"] not in self.names))
        return np.array([self.names.index(q["object"]) if q.get("object") in self.names else -2 - new.index(q["object"]) if q.get("object") else -1 for q in conds])

    def known(self):
        return list(dict.fromkeys(self.names + list(self.lab.objs)))

    def set(self, judge):
        thr = np.asarray(judge.thr, float)
        self.head = (judge, {t: k for k, t in enumerate(judge.texts)}, thr, np.minimum(np.asarray(getattr(judge, "trig", judge.thr), float), thr))

    def revise(self):
        if self.s2 is None or self.rev is not None:
            return
        c = self.chains[int(np.bincount(self.cid).argmax())]
        sheet = films(self.run / "episodes") if self.run is not None else None
        self.rev = (c["key"], ask_author(self.strong or self.s2, self.brief, sorted(c["key"]), self.notes(c), keep=c["star"], objects=self.known(), films=sheet))

    def record(self, i, name, how, where="", kept=None):
        name = scoped(name, where)
        if clash(name, self.taken[i]):
            return False
        self.taken[i] = self.taken[i] + [name]
        self.by[name] = how
        if kept:
            self.kept[name] = kept
        c = self.chains[self.cid[i]]
        c["best_tick"] = c["ticks"]
        self.keep()
        return True

    def refund(self, i, pay):
        self.bank[i] = max(self.bank[i] - pay, 0.0)

    def forget(self, i, names):
        before = len(self.taken[i])
        self.taken[i] = [t for t in self.taken[i] if not within(t, names)]
        self.lost += before - len(self.taken[i])
        return before != len(self.taken[i])

    def which(self, c):
        return next(k for k, x in enumerate(self.chains) if x is c)

    def poll(self):
        if self.built != self.ver:
            self.built = self.ver
            for c in self.chains:
                c["obj"] = self.index(c["conditions"])
        for x in [x for x in self.naming if x[2].done()]:
            self.naming.remove(x)
            i, c, f = x
            try:
                a = f.result()
            except Exception:
                a = None
            name = " ".join(str(a.get("star") or "").split())[:80] if isinstance(a, dict) and a.get("sure") is True else ""
            how = c["conditions"][-1].get("counter") or "stars"
            where = a.get("where") if isinstance(a, dict) and isinstance(a.get("where"), str) else ""
            if name and within(scoped(name, where), self.taken[i]) and not within(scoped(c["star"], c["where"]), self.taken[i]) and (not norm(where) or norm(where) == norm(c["where"])):
                self.record(i, c["star"], how, c["where"], c.get("kept"))
            elif not (name and self.record(i, name, how, a.get("where") or "")):
                c["rises"] += 1
        for x in [x for x in self.checks if x[3].done()]:
            self.checks.remove(x)
            i, names, goal, f, stamp, kind = x
            if stamp != (int(self.cid[i]), int(self.visit[i])):
                goal = None
            try:
                a = f.result()
            except Exception:
                a = None
            votes = self.votes.setdefault(i, {})
            if kind == "flip":
                if goal is None or not isinstance(a, dict):
                    continue
                e, now = tri(a.get("earlier")), tri(a.get("now"))
                if e == 0:
                    self.kfalse[i] = stamp
                if now >= 0:
                    cur, step = votes.get(goal["star"], 0), 1 if now == 1 else -1
                    votes[goal["star"]] = cur + step if cur * step >= 0 else step
                holds = []
                names = []
            else:
                holds = a.get("holds") if isinstance(a, dict) else None
                if not isinstance(holds, list) or len(holds) != len(names) + (stamp[0] == int(self.cid[i]) and bool(x[2]) and x[2].get("kept") is not None):
                    continue
            for nm, h in zip(names + ([goal["star"]] if goal is not None else []), holds):
                v = tri(h)
                if v < 0:
                    continue
                cur, step = votes.get(nm, 0), 1 if v == 1 else -1
                votes[nm] = cur + step if cur * step >= 0 else step
                if nm in names and votes[nm] >= 2:
                    self.admitted.add(nm)
                if goal is not None and nm == goal["star"] and v == 0:
                    self.kfalse[i] = stamp
            gone = [nm for nm in names if votes.get(nm, 0) <= -2]
            for nm in gone:
                votes.pop(nm, None)
                if nm not in self.admitted:
                    self.kept.pop(nm, None)
            real = [nm for nm in gone if nm in self.admitted]
            if real and self.forget(i, real):
                self.keep()
            armed = self.kfalse.get(i) == (int(self.cid[i]), int(self.visit[i])) and (len(goal["conditions"]) < 2 or len(goal["conditions"]) - 2 in self.paid[i]) if goal is not None else False
            if goal is not None and votes.get(goal["star"], 0) >= 2 and armed:
                votes.pop(goal["star"], None)
                self.kfalse.pop(i, None)
                if self.record(i, goal["star"], goal["conditions"][-1].get("counter") or "clip", goal["where"], goal.get("kept")):
                    self.admitted.add(scoped(goal["star"], goal["where"]))
        for x in [x for x in self.reads if x[1].done()]:
            self.reads.remove(x)
            i, f = x
            try:
                a = f.result()
            except Exception:
                a = None
            if not (isinstance(a, dict) and a.get("shown") is True):
                continue
            level = a.get("level") if isinstance(a.get("level"), str) else ""
            earned, unearned = [scoped(e, level) for e in parse_names(a, "earned")], [scoped(u, level) for u in parse_names(a, "unearned")]
            before = list(self.taken[i])
            self.taken[i] = [t for t in self.taken[i] if not within(t, unearned)]
            self.lost += len(before) - len(self.taken[i])
            for e in earned:
                if not within(e, self.taken[i]):
                    self.taken[i], self.by[e] = self.taken[i] + [e], "listed"
            if self.taken[i] != before:
                self.keep()
        if self.rev is not None and self.rev[1].done():
            key, f = self.rev
            self.rev, c = None, repair(f.result(), self.known())
            if c:
                self.asks[key] = self.add(c, key)
        if self.s2 is not None:
            for ci in set(self.cid.tolist()):
                c, a = self.chains[ci], self.asks.get(self.chains[ci]["key"])
                stalled = c["ticks"] - c["best_tick"] > self.stall or (c.get("stalled") and isinstance(a, float) and time.time() - a > 120)
                if stalled and not isinstance(a, Future):
                    self.asks[c["key"]] = ask_author(self.strong or self.s2, self.brief, sorted(c["key"]), self.notes(c), objects=self.known())
                    c["best_tick"], c["stalled"] = c["ticks"], True
        for i in range(self.n):
            key = self.key(i)
            a = self.asks.get(key)
            if isinstance(a, Future):
                if not a.done():
                    continue
                try:
                    c = repair(a.result(), self.known())
                except Exception:
                    c = None
                a = self.asks[key] = self.add(c, key) if c else time.time()
                if c and c["forget"]:
                    for j in range(self.n):
                        if self.key(j) == key and self.forget(j, c["forget"]):
                            self.asks[self.key(j)] = a
                            self.chains[a]["key"] = self.key(j)
                    self.keep()
                    continue
            if isinstance(a, int):
                if a != self.cid[i]:
                    self.restart(i, a)
            elif key != self.chains[self.cid[i]]["key"] and (a is None or time.time() - a > 120) and self.s2 is not None:
                self.asks[key] = ask_author(self.strong or self.s2, self.brief, sorted(key), self.notes(self.chains[self.cid[i]]), objects=self.known())

    def restart(self, i, k):
        self.debt[i] += self.bank[i] + self.pw * self.phi[i]
        self.cid[i], self.stage[i], self.hold[i], self.bank[i], self.phi[i], self.paid[i], self.fired[i] = k, 0, 0, 0.0, 0.0, set(), {}
        self.last_fire[i] = -10 ** 9
        self.alive_chains(set(self.cid.tolist()))

    def __call__(self, patches, frames, hud, d, alive, reset=None):
        n, L = self.n, self.lag + 1
        d, alive = np.asarray(d, bool), np.asarray(alive, bool)
        reset = d if reset is None else np.asarray(reset, bool)
        hud = hud or {}
        picks, star, stars = np.asarray(hud.get("picks", np.zeros(n, int))), np.asarray(hud.get("star", np.zeros(n, bool)), bool), np.asarray(hud.get("stars", np.full(n, -1)))
        rise, entry, star_frame = np.asarray(hud.get("rise", picks)), np.asarray(hud.get("entry", np.zeros(n, bool)), bool), hud.get("star_frame") or {}
        if self.ring is None:
            self.ring = torch.zeros((L,) + tuple(patches.shape), dtype=torch.float16, device=patches.device)
        self.ring[self.t % L].copy_(patches)
        self.frames[self.t % L] = frames.copy() if self.verify else frames
        self.age = np.where(d, 0, self.age) + 1
        ok = torch.as_tensor(self.age > self.lag, device=patches.device)
        prev, before = torch.where(ok[:, None, None], self.ring[(self.t + 1) % L], patches.half()), self.frames[(self.t + 1) % L]
        self.t += 1
        for i in np.flatnonzero(d):
            self.kfalse.pop(i, None)
            self.kdue[i], self.visit[i], self.vborn[i] = [], self.visit[i] + 1, self.t
            if i in self.votes:
                self.votes[i] = {k: v for k, v in self.votes[i].items() if k in self.taken[i]}
        self.poll()
        if self.t % 10 == 0:
            for i in range(n):
                self.past[i].append((self.t, np.array(frames[i])))
        asker = self.strong or self.s2
        if asker is not None:
            for i in np.flatnonzero(entry):
                ring = [f for _, f in self.past[i]][-20::2]
                if len(ring) >= 2:
                    self.reads.append((i, asker.ask(PROGRESS.format(game=self.lab.game, n=len(ring), step=2), [strip(ring, [f"-{2 * (len(ring) - k)} s" for k in range(len(ring))])], key="progress", effort="medium")))
            for i in np.flatnonzero(alive & ((self.t - self.checked >= self.recheck) | np.array([bool(q) and self.t >= q[0][0] for q in self.kdue]))):
                if any(x[0] == i for x in self.checks):
                    continue
                c = self.chains[self.cid[i]]
                names = [t for t in self.taken[i] if t in self.kept]
                goal = c if c.get("kept") and not within(scoped(c["star"], c["where"]), self.taken[i]) else None
                ring = [f for _, f in self.past[i]][-20::2]
                self.checked[i] = self.t
                kind = "now"
                if self.kdue[i] and self.t >= self.kdue[i][0][0]:
                    kind = self.kdue[i].pop(0)[1]
                if kind == "flip" and goal is not None and len(ring) >= 2:
                    a = self.earlier(i, c, len(c["conditions"]) - 2, self.vborn[i], first=True)
                    base = a[0] if a is not None else next((f for t, f in self.past[i] if t >= self.vborn[i]), self.past[i][0][1])
                    frames_ = [base] + ring[-5:]
                    stamp = (int(self.cid[i]), int(self.visit[i]))
                    self.checks.append((i, [], goal, asker.ask(FLIP.format(game=self.lab.game, n=len(frames_), step=2, fact=goal["kept"]), [strip(frames_, ["EARLIER"] + [f"-{2 * (len(frames_) - 1 - k)} s" for k in range(1, len(frames_))])], key="flip", effort="medium"), stamp, "flip"))
                    continue
                if (names or goal is not None) and len(ring) >= 2:
                    facts = "; ".join(f"{k + 1}. {f}" for k, f in enumerate([self.kept[t] for t in names] + ([goal["kept"]] if goal is not None else [])))
                    self.checks.append((i, names, goal, asker.ask(KEPT.format(game=self.lab.game, n=len(ring), step=2, facts=facts), [strip(ring, [f"-{2 * (len(ring) - k)} s" for k in range(len(ring))])], key="kept", effort="medium"), (int(self.cid[i]), int(self.visit[i])), "now"))
        judge, col, thr, trig = self.head
        with torch.no_grad():
            prob = torch.sigmoid(judge(patches, prev).float()).cpu().numpy() if judge is not None else None
        self.program_facts = {text: prob[:, j] for text, j in col.items()} if prob is not None else {}
        if prob is not None:
            if self.last_hit.shape[1] != prob.shape[1]:
                self.last_hit = np.full((n, prob.shape[1]), -10 ** 9)
            self.last_hit[prob >= np.where(np.isfinite(thr), thr, trig)[None, :prob.shape[1]]] = self.t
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
        if self.seen.shape[1] < len(spots):
            self.seen = np.concatenate([self.seen, np.full((n, len(spots) - self.seen.shape[1]), -10 ** 9)], 1)
        self.seen[:, :size.shape[1]][size > 0] = self.t
        r -= self.debt
        self.debt[:] = 0
        for i in range(n):
            c = self.chains[self.cid[i]]
            if d[i]:
                c["lives"] += 1
                r[i] -= self.pw * self.phi[i]
                self.phi[i], self.fresh[i] = 0.0, True
            if reset[i]:
                r[i] -= self.bank[i]
                self.bank[i], self.paid[i], self.fired[i] = 0.0, set(), {}
                self.stage[i], self.hold[i], self.life[i], self.anchor[i], self.first[i], self.born[i] = 0, 0, self.life[i] + 1, {}, {}, self.t
                self.last_fire[i] = -10 ** 9
                self.past[i].clear()
            if self.pending[i] is not None and not self.settle(i, c, self.pending[i], ev, confirmed):
                self.pending[i] = None
            self.probes[i] = [x for x in self.probes[i] if self.settle(i, c, x, ev, confirmed)]
            p0 = self.bank[i] + self.pw * self.phi[i]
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
                        hit = bool(star[i]) if q["counter"] == "stars" else rise[i] >= q["gain"]
                    else:
                        j = col.get(q["text"], -1)
                        p = float(prob[i, j]) if j >= 0 and (q["kind"] == "frame" or self.age[i] > self.lag) else 0.0
                        if self.verify or k == K - 1:
                            if self.verify and not d[i] and j >= 0 and (q["kind"] == "frame" or self.age[i] > self.lag) and p >= (thr[j] if np.isfinite(thr[j]) else self.band) and self.pending[i] is None and self.wait[i] <= 0 and self.lab.s2 is not None and k in nxt and self.grounded(i, c, k) and self.chained(i, c, k) and self.follows(i, c, k, col):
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
                if self.verify and self.probe and len(self.probes[i]) < 3 and self.wait[i] <= 0 and not d[i] and (self.near[i] >= 0.5 or self.t - self.last_fire[i].max() <= self.follow) and self.lab.s2 is not None:
                    ks = [k for k in nxt if self.grounded(i, c, k) and self.chained(i, c, k) and self.follows(i, c, k, col)
                          and (conds[k]["kind"] == "frame" or self.age[i] > self.lag) and k not in [x[1] for x in self.probes[i] + [self.pending[i] or (0, -1)]]]
                    if ks:
                        ps = [float(prob[i, col[conds[k]["text"]]]) if prob is not None and conds[k]["text"] in col else 0.0 for k in ks]
                        low = [k for k in ks if c["reached"][k] == min(c["reached"][x] for x in ks)]
                        k = ks[int(np.argmax(ps))] if max(ps) >= self.band else low[self.rng.integers(len(low))]
                        f = self.offer(i, patches, prev, frames, before, "verify", c, k)
                        self.wait[i] = self.probe
                        self.probes[i].append((int(self.cid[i]), k, self.t, f, self.life[i], self.cand[i]))
                if fired:
                    self.bank[i] += sum(self.pay(c, k) for k in fired if k not in self.paid[i])
                    self.paid[i] |= set(fired)
                    self.stage[i], ev[i] = max(fired) + 1, True
                    for k in fired:
                        self.fire(i, c, k, frames[i], patches[i])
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
                nx = self.nxt(c, self.stage[i], fitted=True)
                vs = {j: min(size[i, j] / self.ph, 1.0) for j in {int(c["obj"][k]) for k in nx if 0 <= c["obj"][k] < len(spots)}}
                for j, v in vs.items():
                    if v >= 0.8 and j not in self.anchor[i] and self.chained(i, c, next(k for k in nx if c["obj"][k] == j)):
                        self.anchor[i][j] = (np.array(frames[i]), patches[i].half().cpu().numpy().copy(), self.t)
                        self.first[i].setdefault(j, self.anchor[i][j])
                self.near[i] = max(vs.values(), default=0.0)
                self.phi[i] = vs.get(int(c["obj"][nx[0]]), 0.0) if nx else 0.0
                r[i] += self.gamma * (self.bank[i] + self.pw * self.phi[i]) - p0
            goal[i] = c["goal"][min(self.stage[i], K - 1)]
            if stars[i] >= 0:
                if self.fresh[i]:
                    self.fresh[i] = False
                    counted = [t for t in self.taken[i] if self.by.get(t) in ("stars", "listed")]
                    if stars[i] < len(counted):
                        drop = set(counted[int(stars[i]):])
                        self.taken[i] = [t for t in self.taken[i] if t not in drop]
                        self.lost += len(drop)
                        self.keep()
                    self.smax[i] = int(stars[i])
                elif 0 <= self.smax[i] < stars[i]:
                    if asker is not None:
                        now = unjpg(star_frame[i]) if star_frame.get(i) else frames[i]
                        self.naming.append((i, c, asker.ask(NAME.format(game=self.lab.game, counter="stars", star=json.dumps(c["star"])), [board([(now, before[i] if before is not None and not star_frame.get(i) else now)], True)], key="name", effort="medium")))
                    else:
                        c["rises"] += 1
                    c["best_tick"] = c["ticks"]
                    self.smax[i] = int(stars[i])
                    self.keep()
                self.smax[i] = max(self.smax[i], int(stars[i]))
        out = r, ev, goal, self.stage.copy()
        return (*out, confirmed) if self.verify else out

    def fire(self, i, c, k, frame, patch):
        c["reached"][k] += 1
        if k + 1 > c["best"]:
            c["best"], c["best_tick"] = k + 1, c["ticks"]
        if c.get("kept") and k == len(c["conditions"]) - 2:
            self.kdue[i] = [(self.t, "flip"), (self.t + 100, "now"), (self.t + 600, "now")]
        p = None if patch is None else patch.half().cpu().numpy().copy() if torch.is_tensor(patch) else np.asarray(patch)
        self.fired[i][k] = (None if frame is None else np.array(frame), p, self.t)
        self.last_fire[i, k] = self.t

    def keep(self):
        if self.run is None:
            return
        try:
            (self.run / "taken.json").write_text(json.dumps({"envs": [list(t) for t in self.taken], "by": {k: v for k, v in self.by.items() if any(k in t for t in self.taken)}, "kept": {k: v for k, v in self.kept.items() if any(k in t for t in self.taken)},
                                                             "admitted": sorted(k for k in self.admitted if any(k in t for t in self.taken)), "stars": [int(x) for x in self.smax]}))
        except OSError as e:
            say(keep_error=str(e)[:200])

    def pay(self, c, k):
        if k == len(c["conditions"]) - 1:
            return self.earn if c["conditions"][k]["kind"] == "clip" else 0.0
        return min(2.0 * 2 ** k, self.top)

    def settle(self, i, c, x, ev, confirmed):
        ci, k, tick, f, life, cand = x
        same = life == self.life[i]
        if ci != self.cid[i] or (same and k < self.stage[i]):
            f.cancel()
            return False
        if not f.done():
            return True
        pay = self.pay(c, k)
        held = getattr(f, "sample", None)
        if not f.cancelled() and f.result() == 1 and held is not None:
            g = getattr(f, "strong", None)
            if g is None:
                q = c["conditions"][k]
                seq = q["kind"] == "clip" and len(cand) > 4 and cand[4] is not None
                pair = q["kind"] == "clip" and cand[3] is not None
                what = STRIP if seq else "The image shows an EARLIER frame (left) and the frame NOW (right) of the game screen." if pair else "The image shows one frame of the game screen."
                text = LOOK.format(game=self.lab.game, context=c["context"], what=what, about="of the change from EARLIER to NOW" if pair or seq else "of this frame", text=q["text"],
                                   ident=IDENT.format(obj=q["object"]) if q.get("object") else "")
                img = cand[4] if seq else np.asarray(board([(cand[1], cand[3])], True)) if pair else cand[1]
                if self.run is not None:
                    try:
                        (self.run / "strong").mkdir(exist_ok=True)
                        path = self.run / "strong" / f"{self.t}_{i}_{k}.jpg"
                        Image.fromarray(np.ascontiguousarray(img)).resize((2 * img.shape[1], 2 * img.shape[0]), Image.NEAREST).save(path, quality=92)
                        if len(self.strong_files) == self.strong_files.maxlen:
                            Path(self.strong_files[0]).unlink(missing_ok=True)
                        self.strong_files.append(str(path))
                        img = path
                    except OSError:
                        pass
                f.strong = (self.strong.ask(text, [img], key="strong", effort="medium"), text, img, 0)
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
                f.strong = (self.strong.ask(text, [img], key="strong", effort="medium"), text, img, 1)
                return True
            f.strong = None
            v = parse_look(a)
            if v == -1:
                self.strong_null += 1
                return False
            ok = v == 1
            self.lab.decide(held, ok)
            if not ok:
                self.strong_no += 1
                return False
        if not f.cancelled() and f.result() == 1:
            final = k == len(c["conditions"]) - 1 and c["conditions"][k]["kind"] == "clip" and (self.strong is None or held is not None)
            if final:
                self.record(i, c["star"], "clip", c["where"], c.get("kept"))
            confirmed.append((i, self.t - tick, pay, same or final, final))
            if same:
                self.bank[i] += pay if k not in self.paid[i] and not final else 0.0
                self.paid[i].add(k)
                if cand is not None and cand[0] >= 0:
                    self.anchor[i][cand[0]] = (*cand[1:3], self.t)
                self.fire(i, c, k, cand[1] if cand is not None else None, cand[2] if cand is not None else None)
                self.stage[i], ev[i] = max(self.stage[i], k + 1), True
            else:
                c["reached"][k] += 1
        return False

    def grounded(self, i, c, k):
        o = int(c["obj"][k])
        if o >= 0:
            return self.t - self.seen[i, o] <= self.recent
        return self.near[i] >= 0.5 or k == self.stage[i] or (k > 0 and self.t - self.last_fire[i, k - 1] <= self.follow)

    def follows(self, i, c, k, col):
        q = c["conditions"][k]
        if q["kind"] != "clip" or not q.get("object"):
            return True
        for p, cond in reversed(list(enumerate(c["conditions"][:k]))):
            if cond.get("object") != q["object"]:
                return True
            if cond["kind"] == "frame":
                j = col.get(cond["text"], -1)
                hit = self.last_hit[i, j] if 0 <= j < self.last_hit.shape[1] else -10 ** 9
                return self.t - max(hit, self.last_fire[i, p]) <= self.follow
        return True

    def chained(self, i, c, k):
        o = int(c["obj"][k])
        first = next((j for j in range(len(c["conditions"])) if c["obj"][j] == o), k) if o != -1 else k
        prev = [j for j in range(first) if c["obj"][j] != -1 and c["obj"][j] != o]
        if not prev:
            return True
        return any(j in self.paid[i] for j in prev) or any(0 <= c["obj"][j] < self.seen.shape[1] and self.seen[i, int(c["obj"][j])] >= self.born[i] for j in prev)

    def nxt(self, c, stage, fitted=False):
        g = [k for k in range(stage, len(c["conditions"])) if c["conditions"][k]["kind"] != "counter" and (c["obj"][k] >= 0 or not fitted)]
        if not g:
            return []
        o = c["obj"][g[0]]
        return [k for k in g if c["obj"][k] == o] + [k for k in g if c["obj"][k] != o][:self.ahead]

    def earlier(self, i, c, k, since=None, first=False):
        o, since = int(c["obj"][k]), self.born[i] if since is None else since
        prev = [j for j in sorted(self.fired[i]) if j < k and self.fired[i][j][2] >= since and self.fired[i][j][0] is not None and self.fired[i][j][1] is not None]
        if prev:
            return self.fired[i][prev[-1]]
        a = (self.first[i] if first else self.anchor[i]).get(o)
        return a if a is not None and a[2] >= since else None

    def offer(self, i, patches, prev, frames, before, why, c, k=None):
        conds = tuple((q["text"], q["kind"]) for q in c["conditions"] if q["kind"] != "counter")
        if not conds:
            return
        b = before[i].copy() if before is not None and self.age[i] > self.lag else None
        args = (i, self.t, np.array(frames[i]), patches[i].half().cpu().numpy().copy(), prev[i].half().cpu().numpy().copy())
        seq = None
        if why == "verify":
            o = int(c["obj"][k])
            if c["conditions"][k]["kind"] == "clip":
                a = self.earlier(i, c, k)
                if a is not None:
                    b, args = a[0].copy(), args[:4] + (a[1],)
                    seq = self.strip(i, b, args[2], a[2])
                else:
                    seq = self.strip(i, None, args[2])
            self.cand[i] = (o, args[2], args[3], b, seq)
        if k is None:
            self.lab.offer(*args, why, conds, b, ctx=c["context"])
        elif why == "verify":
            hold = self.strong is not None and (self.pay(c, k) >= self.strong_min or k == len(c["conditions"]) - 1)
            return self.lab.verify(*args[:2], (c["conditions"][k]["text"], c["conditions"][k]["kind"]), args[2], args[3].copy(), args[4].copy(), b, c["conditions"][k].get("object"), hold, seq, ctx=c["context"])
        else:
            self.lab.audit(*args[:2], (c["conditions"][k]["text"], c["conditions"][k]["kind"]), *args[2:], b, c["conditions"][k].get("object"), ctx=c["context"])

    def strip(self, i, b, now, since=-1):
        ring = [(t, f) for t, f in self.past[i] if t >= since]
        if b is None and ring:
            b, ring = ring[0][1], ring[1:]
        if b is None or len(ring) < 2:
            return None
        pick = lambda back: min(ring, key=lambda x: abs(x[0] - (self.t - back)))[1]
        return strip([b, pick(60), pick(30), now], ("EARLIER", "6 s ago", "3 s ago", "NOW"))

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
                say(detector_error=f"{type(e).__name__} {str(e)[:200]}")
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
            X, B = self.lab.rows_x([rows[i] for i in tr], self.dev), [rows[i]["box"] for i in tr]
            if self.flip is not None:
                X = torch.cat([X, self.flip(np.stack([unjpg(rows[i]["jpg"]) for i in tr]), self.dev).to(X.dtype)])
                B += [None if b is None else (W - b[2], b[1], W - b[0], b[3]) for b in B]
            v = fit(X, B, device=self.dev, **({"steps": int(np.clip(30 * len(X) // 64, 300, 3000))} | kw)) | {"text": name}
            del X
            sp = Spot(v, self.dev)
            Xt = self.lab.rows_x([rows[i] for i in te], self.dev)
            p = torch.cat([sp(Xt[a:a + 256])[0] for a in range(0, len(te), 256)]).cpu().numpy()
            del Xt
            f, t = max((2 * ((p >= t) & y[te]).sum() / max((p >= t).sum() + y[te].sum(), 1), t) for t in np.linspace(0.05, 0.95, 19))
            rep |= {"f1": round(float(f), 3), "thr": round(float(t), 2)}
            say(detector=name, **rep)
            if f < f1:
                continue
            sp.thr = float(t)
            if self.lab.objects is not None:
                (self.lab.objects / o["slug"]).mkdir(parents=True, exist_ok=True)
                torch.save(v | {"thr": sp.thr, "report": rep}, self.lab.objects / o["slug"] / "head.pt")
            self.spots, self.names = self.spots + [sp], self.names + [name]
            with self.lab.lock:
                o["fit"], o["rows"], self.ver = True, [], self.ver + 1

    def frontier(self):
        best = np.array([1 + max((k for k in range(len(c["reached"])) if c["reached"][k] > 0), default=-1) for c in self.chains])
        return (self.stage > 1) & (self.stage >= best[self.cid])

    def stats(self):
        judge, col, thr, _ = self.head
        rows = []
        for ci in np.unique(self.cid):
            c = self.chains[ci]
            for k, q in enumerate(c["conditions"]):
                t, j = q["text"], col.get(q["text"], -1)
                h = self.lab.hist.get(t) or ()
                rows.append({"chain": int(ci), "k": k, "text": t[:48], "paid": int(c["reached"][k]), "audits": len(h), "prec": round(float(np.mean(h)), 2) if h else None,
                             "susp": self.lab.suspended(t), "pos": self.lab.positives(t), "thr": round(float(thr[j]), 3) if j >= 0 and np.isfinite(thr[j]) else None})
        objs = {k[:40]: {"boxes": self.lab.nbox(k), "frames": len(o["rows"]), "nulls": o["nulls"], "fit": o["fit"], "f1": (o["report"] or {}).get("f1")} for k, o in list(self.lab.objs.items())}
        c = self.chains[int(np.bincount(self.cid).argmax())]
        return {"chains": len(self.chains), "stage_mean": round(float(self.stage.mean()), 2), "bank": round(float(self.bank.mean()), 2), "strong": [self.strong_n, self.strong_no, self.strong_null],
                "taken": sorted({t for ts in self.taken for t in ts}), "rises": int(sum(x["rises"] for x in self.chains)), "lost": self.lost, "since_best": round((c["ticks"] - c["best_tick"]) / 36000, 2),
                "conds": rows, "objects": objs} | self.lab.stats() | (self.s2.stats() if self.s2 is not None else {})

    def notes(self, c=None):
        c = c or self.chains[int(np.bincount(self.cid).argmax())]
        h = max(c["ticks"] / 36000, 1e-9)
        rows = []
        for k, q in enumerate(c["conditions"]):
            p = self.lab.precision(q["text"])
            rows.append(f"{k + 1}. {q['text']}: {c['reached'][k]} ({c['reached'][k] / h:.1f} per hour)" + (f", audited precision {p:.2f}" if p is not None else "") + (", suspended" if self.lab.suspended(q["text"]) else ""))
        envs = [i for i in range(self.n) if self.cid[i] == self.which(c)]
        unnamed = max(int(self.smax[envs].max()) - len([t for t in self.taken[envs[0]] if self.by.get(t) in ("stars", "listed")]), 0) if envs and self.smax[envs].max() >= 0 else 0
        extra = f" The counter rose {c['rises']} times without the earned reward being identified; {unnamed} counted rewards are not in the earned list." if c["rises"] or unnamed else ""
        return (f"chain for {c['star']}: {c['lives']} lives in {c['ticks'] / 36000:.1f} env-hours, no new condition reached for {(c['ticks'] - c['best_tick']) / 36000:.1f} env-hours; lives reaching each condition: "
                + "; ".join(rows) + "." + extra + " If you keep this objective, keep the exact text of every condition the agent reached.")

    def close(self):
        self.lab.close()
