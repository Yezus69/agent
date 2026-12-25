"""A mind at home. A model that already sees and reads learns from the practice games what somebody who knows the way would say at a glance: what one is after, where to go next, which button is wanted there. Nothing it says is written by hand and no paid model speaks in it.
python -m yard.home learn <sights folder> <out>            goes on as long as --hours; new sights are taken up as they come in; asked about --exam every so often
python -m yard.home ask <sights folder> <out> [--lora x]   how often does it point the right way?"""
import argparse
import base64
import json
import math
import os
import queue
import random
import re
import threading
import time
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F

from yard.sheet import BIG, HIGH, WIDE, Sheet, turned
from yard.stage import HOME, PAD, metres

BASE = "/home/yezus/.cache/huggingface/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
KNOWS = "\nThe child knows this too."  # with this the booklet ends in what a mind is told (yard/mind.py)
SIDES = ["ahead", "ahead right", "right", "behind right", "behind", "behind left", "left", "ahead left"]  # each an eighth of a turn further to the right
ASK = """{game}
Read a while ago: {notes}
On the screen is written now: {lines}
The big picture is what the child at the gamepad sees now; the small ones under it what it last saw to its left, behind it and to its right (black: it has not looked there lately).
Tell the child what to do, as one JSON object: {{"after": what it is after now, in a few words, "press": the button wanted there, or null, "go": the way there in up to 4 spots, from each straight on to the next, [[x, y], ...] from 0 to 1000 over all pictures; for the part that is in none of them a direction ("left", "behind right" ...); or "stay"}}"""


# ---- what is seen, and what somebody who knows the way would say to it
class Sights:
    """Written down while the practice runs: now and then the sheet a mind would be shown, what is read in the picture, and what somebody who knows the way would point at"""

    def __init__(self, folder, every=20, maps=False):
        """every: ticks of a body from one to the next. maps: with them the direction in which everything lies that the sheet shows, to mark answers with"""
        self.folder, self.every, self.maps, self.n, self.books = Path(folder), every, maps, 0, set()
        self.folder.mkdir(parents=True, exist_ok=True)
        self.name = f"{time.strftime('%m%d_%H%M%S')}_{random.getrandbits(24):06x}"
        (self.folder / self.name).mkdir()
        self.log = open(self.folder / f"{self.name}.jsonl", "a")

    def keep(self, b, t, rgb, way, yaw, truth, depth):
        """Every fifth tick t of the player, of every body b: rgb, truth, depth of this moment, as the game has them; way, yaw: how the body feels it has gone and turned"""
        far = metres(depth, truth[29], truth[30])
        if (t + 5 * b.i) % self.every == 0 and truth[48] > 0 and truth[30] > 0 and rgb.std() > 6:
            self._write(b, b.around.sheet(t, rgb, way, yaw, -1 if b.guise.flip else 1), truth, far)
        b.around.keep(t, rgb, way, yaw, (truth[:31].copy(), far.astype(np.float16)))

    def _write(self, b, sheet, truth, far):
        from yard.crowd import ahead, direct, lifted, rightward

        w, talk, views = b.stage.wish(), truth[42] > 0, [(truth, far), *(p and p[4] for p in sheet.parts)]
        if plain(w.get("what", "")).lower() == "errand":  # a place somebody makes up to practise being sent: nobody can know it
            return
        if b.about.get("title") and b.name not in self.books:
            self.books.add(b.name)
            (self.folder / f"book_{b.name}.json").write_text(json.dumps(b.about))
        legs = [] if talk else ahead(truth, views)
        way = [sheet.place(q[0] - 1 if q[0] else None, *q[1:]) if len(q) == 3 else (q[0],) for q in legs]
        self.n += 1
        pic = f"{self.name}/{self.n:07d}"
        cv2.imwrite(str(self.folder / f"{pic}.jpg"), sheet.picture()[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
        if self.maps:
            np.save(self.folder / f"{pic}.npy", np.stack([lifted(truth, v) if v else np.zeros((15, 20), np.int16) for v in views]))
        lines = b.read["lines"][:16] if b.read and (b.guise.of == np.arange(len(b.guise.of))).all() else None  # else this player's names for the buttons are not those in the picture
        notes = [x for x in b.notes if x not in lines][-8:] if lines else []
        go = ((truth[53:56] - truth[32:35]) / max(0.1, truth[40])).tolist()
        path = truth[65 : 65 + 3 * int(truth[64])].reshape(-1, 3) if truth[64] else truth[53:56][None]
        first = path[direct(truth[32:35], path, max(0.1, truth[40]))][-1]  # so far one can run straight on: the right way
        self.log.write(json.dumps(dict(pic=pic + ".jpg", game=b.name, seed=b.seed, t=b.t, lines=lines, notes=notes, legs=way, of=legs[0][0] if legs and len(legs[0]) == 3 else None, right=float(rightward(truth, first)), away=float(np.linalg.norm((first - truth[32:35])[[0, 2]]) / max(0.1, truth[40])),
                                       ago=[p and sheet.t - p[0] for p in sheet.parts], press=int(truth[58]), near=float(np.hypot(go[0], go[2])), talk=bool(talk), looking=bool(truth[57]), verb=w.get("verb", ""), what=w.get("what", ""), yes=int(b.stage.head[10])), default=float) + "\n")
        self.log.flush()


def plain(s):
    return re.sub(r"\s+", " ", re.sub(r"\([^)]*\)|[_#0-9]+", " ", str(s))).strip()


DOING = set("ask beat touch take enter visit ride board haul carry get find look open light wake lower raise gather fetch lay win use talk kill fight push pull climb cross reach bring feed plant cook wash catch free save return leave follow escort stop start turn throw break dig build buy sell read wait".split())


def question(s, books, folder):
    if s["game"] not in books:
        books[s["game"]] = json.loads((folder / f"book_{s['game']}.json").read_text())
    from yard.mind import opening

    return ASK.format(game=opening(books[s["game"]]).split(KNOWS)[0], lines=" | ".join(s["lines"]) if s["lines"] else "(read it yourself)", notes=" | ".join(s["notes"]) or "nothing")


def answer(s):
    """What is to be said"""
    if s["talk"]:
        return json.dumps(dict(after="read on", press=PAD[s["yes"]] if s["yes"] >= 4 else "a", go="stay"))
    verb, what = plain(s["verb"]).lower(), plain(s["what"]) or "the goal"
    what = re.sub(rf"^({verb}|to) ", "", what, flags=re.I) if verb else what
    after = f"look for {what}" if s["looking"] else what if what.split()[0].lower() in DOING else f"{verb if verb not in ('', 'go') else 'go to'} {what}"
    spot = lambda q: [round(1000 * v) for v in q] if len(q) == 2 else SIDES[round(q[0] / (math.pi / 4)) % 8]
    return json.dumps(dict(after=after, press=PAD[s["press"]] if s["press"] >= 4 and s["near"] < 4 else None, go=[spot(q) for q in s["legs"]]))


def bearing(go, s, maps):
    """What was said, of several spots the first -> in which direction from the player it lies, in radians to the right; None: nowhere"""
    go = go[0] if isinstance(go, list) and go and isinstance(go[0], (list, str)) else go
    if isinstance(go, (list, tuple)) and len(go) == 2 and all(isinstance(x, (int, float)) for x in go):
        k, u, v = Sheet(0, None, [True if a else None for a in s["ago"]]).find(go[0] / 1000, go[1] / 1000)
        return math.radians(float(maps[0 if k is None else k + 1][int(v * 15), int(u * 20)]))
    go = " ".join(re.findall(r"[a-z]+", go.lower())) if isinstance(go, str) else ""
    return SIDES.index(go) * math.pi / 4 if go in SIDES else None


# ---- the model, and the small part of it that learns
FROM = 8  # the layers below this one stay as they are: what they do is known, and learning costs less


class Low(nn.Module):
    """A layer that stays as it is, and beside it a narrow one that learns"""

    def __init__(self, base, r=32):
        super().__init__()
        self.base, self.a, self.b, self.r = base, nn.Parameter(torch.randn(r, base.in_features, device=base.weight.device) / math.sqrt(r)), nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device)), r

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.a.to(x.dtype)), self.b.to(x.dtype)) * 2


@torch.no_grad()
def melt(M):
    """What was learned becomes part of the weights: the same answers, sooner"""
    for name, m in list(M.named_modules()):
        if isinstance(m, Low):
            m.base.weight += (m.b @ m.a * 2).to(m.base.weight.dtype)
            at, last = name.rsplit(".", 1)
            setattr(M.get_submodule(at), last, m.base)
    return M


class Reading:
    """Words with one picture each -> what the model takes in"""

    def __init__(self):
        from transformers import AutoImageProcessor, AutoTokenizer

        self.eye, self.tokenizer = AutoImageProcessor.from_pretrained(BASE, local_files_only=True), AutoTokenizer.from_pretrained(BASE, local_files_only=True, padding_side="left")
        self.sign = self.tokenizer.convert_tokens_to_ids("<|image_pad|>")

    def talk(self, text):
        """The question about a picture, as the model is spoken to"""
        return self.tokenizer.apply_chat_template([dict(role="user", content=[dict(type="image"), dict(type="text", text=text)])], tokenize=False, add_generation_prompt=True)

    def __call__(self, text, images):
        x = self.eye(images=images, return_tensors="pt")
        x = dict(x, **self.tokenizer([t.replace("<|image_pad|>", "<|image_pad|>" * int(n)) for t, n in zip(text, x["image_grid_thw"].prod(-1) // 4)], return_tensors="pt", padding=True))
        return dict(x, mm_token_type_ids=(x["input_ids"] == self.sign).int())


on = lambda x, dev: {k: v.to(dev) for k, v in x.items()}


def model(card, lora="", r=32):
    from transformers import AutoModelForImageTextToText

    M = AutoModelForImageTextToText.from_pretrained(BASE, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).to(f"cuda:{card}")
    M.requires_grad_(False)
    for name, m in list(M.named_modules()):
        if "language_model" in name and isinstance(m, nn.Linear) and int((re.search(r"layers\.(\d+)\.", name) or [0, -1])[1]) >= FROM and name.split(".")[-1] in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
            at, last = name.rsplit(".", 1)
            setattr(M.get_submodule(at), last, Low(m, r))
    if lora:
        M.load_state_dict(torch.load(lora, map_location=f"cuda:{card}", weights_only=True), strict=False)
    return M, Reading()


def words(P, s, books, folder, said=None, bare=False):
    """The question, and what is to be said to it; bare: without the booklet, for not every game has one"""
    q = question(s, books, folder)
    return P.talk(q[q.index("Read a while ago:") :] if bare else q) + (said + "<|im_end|>\n" if said else "")


def rows(folder, seen=None):
    """All that was written down so far; seen: how far each file was read before"""
    out, seen = [], {} if seen is None else seen
    for f in sorted(folder.glob("*.jsonl")):
        with open(f) as h:
            h.seek(seen.get(f.name, 0))
            while (l := h.readline()).endswith("\n"):
                out.append(json.loads(l))
                seen[f.name] = h.tell()
    return out


@torch.inference_mode()
def ask(M, P, S, folder, many=16, single=False):
    """-> for every sight what it says; and how often it points the right way"""
    books, said, times = {}, [], []
    M.eval()
    for i in range(0, len(S), many):
        part = S[i : i + many]
        pics = [shown(s, folder, single) for s in part]
        x = on(P([words(P, s, books, folder) for s in part], pics), M.device)
        t = time.time()
        with torch.autocast("cuda", torch.bfloat16):
            y = M.generate(**x, max_new_tokens=90, do_sample=False)
        times.append(time.time() - t)
        said += P.tokenizer.batch_decode(y[:, x["input_ids"].shape[1] :], skip_special_tokens=True)
    return said, float(np.median(times))


class Shared:
    """One model for all bodies in this program: questions that come in together are answered together"""

    one, lock = None, threading.Lock()

    @classmethod
    def get(cls):
        with cls.lock:
            cls.one = cls.one or cls()
        return cls.one

    def __init__(self):
        self.file, self.jobs, self.age, self.asked = os.environ.get("HOME_MIND", ""), queue.Queue(), 0, 0
        self.M, self.P = model(int(os.environ.get("HOME_CARD", 2)), self.file)
        self.live = bool(os.environ.get("HOME_LIVE"))  # it goes on learning while it plays: what is new is taken over now and then
        (self.M if self.live else melt(self.M)).eval()
        threading.Thread(target=self._serve, daemon=True).start()

    @torch.inference_mode()
    def _serve(self):
        while True:
            jobs = [self.jobs.get()]
            time.sleep(0.03)
            if self.live and time.time() - self.asked > 20:
                self.asked, new = time.time(), os.path.getmtime(self.file)
                if new != self.age:
                    self.M.load_state_dict(torch.load(self.file, map_location=self.M.device, weights_only=True), strict=False)
                    self.age = new
            while len(jobs) < 8 and not self.jobs.empty():
                jobs.append(self.jobs.get())
            try:
                x = on(self.P([self.P.talk(q) for q, _, _ in jobs], [p for _, p, _ in jobs]), self.M.device)
                with torch.autocast("cuda", torch.bfloat16):
                    y = self.M.generate(**x, max_new_tokens=90, do_sample=False)
                for (*_, out), raw in zip(jobs, self.P.tokenizer.batch_decode(y[:, x["input_ids"].shape[1] :], skip_special_tokens=True)):
                    out.set_result(raw)
            except Exception as e:
                [out.set_exception(RuntimeError(str(e)[:200])) for *_, out in jobs if not out.done()]


class Home:
    """The mind at home as one that is talked to like the others (yard/mind.py): it is told the same, and its answer comes in their words"""

    def __init__(self, model, think):
        self.game, self.notes, self.spent, self.all = "", {}, defaultdict(int), Shared.get()

    def ask(self, text, jpg=None):
        if jpg is None:
            return "{}"
        if KNOWS in text:
            self.game = text.split(KNOWS)[0]
        lines = text.split("On the screen I read: ")[1].split(" | ") if "On the screen I read: " in text else []
        old = [x for x in self.notes if x not in lines][-8:]
        for x in lines:
            if len(x.split()) > 2:
                self.notes.pop(x, None)
                self.notes[x] = True
        pic, out = cv2.imdecode(np.frombuffer(base64.b64decode(jpg), np.uint8), 1)[..., ::-1].copy(), Future()
        self.all.jobs.put((ASK.format(game=self.game, notes=" | ".join(old) or "nothing", lines=" | ".join(lines[:16]) or "(read it yourself)"), pic, out))
        raw = out.result(20)
        try:
            d = json.loads(re.search(r"\{.*\}", raw, re.S)[0])
        except (TypeError, ValueError):
            return raw
        go, press = d.get("go"), d.get("press")
        dots = lambda q: [round(q[0] * WIDE / 1000), round(q[1] * HIGH / 1000)] if isinstance(q, list) and len(q) == 2 and all(isinstance(v, (int, float)) for v in q) else q
        return json.dumps(dict(sees="", after=str(d.get("after", "")), say=str(d.get("after", "")), press=press and (press if go == "stay" else f"{press} there"), go=[dots(q) for q in go] if isinstance(go, list) and go and isinstance(go[0], (list, str)) else dots(go), end=None, note=""))

    def close(self):
        pass

    up = stop = close


APART = "drowned_keys", "errand_town", "red_ridge", "sunken_crypts", "grand_workshop"  # nobody ever practises these: with them it is examined


def dull(x, r):
    """Many games draw fewer dots than ours"""
    if r.random() < 0.5:
        k = r.uniform(0.35, 0.9)
        x[:BIG] = cv2.resize(cv2.resize(x[:BIG], None, fx=k, fy=k, interpolation=cv2.INTER_AREA), (WIDE, BIG), interpolation=cv2.INTER_CUBIC)
    return x


def shown(s, folder, single):
    """The sheet; single: without what was seen lately"""
    x = cv2.imread(str(folder / s["pic"]))[..., ::-1].copy()
    x[BIG:] *= not single
    return x


def paid(name, S, folder, think="low", single=False):
    """The same sights before a mind that is paid for, asked as it is in play (yard/mind.py); its answers in our own words"""
    from yard.mind import begin, opening, picture, understood

    books = {}

    def one(s):
        question(s, books, folder)
        old = "It said a while ago: " + " | ".join(s["notes"]) + ". " if s["notes"] else ""
        try:
            talk = begin(name, think)
            t = time.time()
            raw = talk.ask(f"{opening(books[s['game']])}[{s['t'] / 10:.0f} s] The child: {old}On the screen I read: " + (" | ".join(s["lines"]) if s["lines"] else "(read it yourself)"), picture(shown(s, folder, single)))
            took = time.time() - t
            talk.close()
        except (RuntimeError, OSError, StopIteration, ValueError, KeyError) as e:
            return "", 0.0, str(e)[:200]
        d = understood(raw)
        go = d and d["go"]
        go = [[round(1000 * v) for v in q[1]] if q[0] == "at" else SIDES[round(q[1] / (math.pi / 4)) % 8] for q in go] if isinstance(go, list) else go
        return json.dumps(dict(after=d["after"], go=go, press=d["press"] and d["press"][0])) if d else "", took, raw

    with ThreadPoolExecutor(6) as pool:
        out = list(pool.map(one, S))
    return [o[0] for o in out], float(np.median([o[1] for o in out])), [o[2] for o in out]


def marks(S, said, folder):
    """The right way: the spot, or the direction, lies within 30 degrees of the way from where the player stands"""
    by = defaultdict(lambda: defaultdict(list))
    for s, raw in zip(S, said):
        try:
            d = json.loads(re.search(r"\{.*\}", raw, re.S)[0])
        except (TypeError, ValueError):
            d = {}
        d = d if isinstance(d, dict) else {}
        a = None if s["talk"] else bearing(d.get("go"), s, np.load(folder / s["pic"].replace(".jpg", ".npy")))
        for g in (s["game"], "all"):
            q = by[g]
            q["readable"].append(bool(d))
            if s["talk"]:
                q["reads on in a talk"].append(d.get("press") == PAD[s["yes"]] if s["yes"] >= 4 else d.get("press") == "a")
                continue
            hit = a is not None and abs(turned(a - s["right"])) < math.pi / 6
            q["right way"].append(hit)
            q["straight ahead would do"].append(abs(turned(s["right"])) < math.pi / 6)
            q["right way, seen now" if s["of"] == 0 else "right way, seen lately" if s["of"] else "right way, not seen"].append(hit)
    return {g: {k: [round(float(np.mean(v)), 3), len(v)] for k, v in q.items()} for g, q in by.items()}


def gather(a):
    """The player lives alone and what it sees is written down. --lives n: so many in layouts nobody practises, to examine a mind with; 0: practice, beginning anywhere in a game, as long as --hours"""
    from yard import crowd
    from yard.examset import SEEDS
    from yard.learn import EYES, games_of

    crowd.Stage = partial(crowd.Stage, twin=False)  # nobody looks ahead here: half the memory
    games = games_of(a)
    lives = [(g, SEEDS + 500_000 + 1000 * i + k, 0.2) for k in range(a.lives) for i, g in enumerate(games)] or None
    c, n = crowd.Crowd(games, a.batch, f"cuda:{a.card}", EYES, card=a.card, seed=a.seed + 2, share=0.0, learn=False, loose=0.3 * (not lives), lives=lives and list(lives), room=a.home, log=str(a.sights) + ".log", told=(0, 0), sights=a.sights, fast=True), len(lives or ())
    c.sights.maps = bool(lives)
    if a.brain:
        c.load(a.brain)
    t0, done, said = time.time(), 0, 0
    while time.time() - t0 < a.hours * 3600 and not (lives and done >= n) and not Path(str(a.sights) + ".STOP").exists():
        if lives:
            for b in c.bodies:
                b.limit = 900
        c.tick()
        done += len(c.done)
        c.done.clear()
        if time.time() - said > 60:
            said = time.time()
            print(done, "lives", c.sights.n, "sights", c.ticks, "ticks", round(time.time() - t0), "s", flush=True)
    print(done, "of", n, "lives", c.sights.n, "sights", round(time.time() - t0), "s", flush=True)
    os._exit(0)


def learn(a):
    """One learner on every card; all of them hold the same weights and learn from different sights"""
    cards = [int(c) for c in a.cards.split(",")]
    a.out.mkdir(parents=True, exist_ok=True)
    port = 29000 + os.getpid() % 900
    crew = [mp.get_context("spawn").Process(target=_learn, args=(r, cards, port, a)) for r in range(1, len(cards))]
    [p.start() for p in crew]
    _learn(0, cards, port, a)
    [p.join(30) for p in crew]


def _learn(rank, cards, port, a):
    torch.set_num_threads(4)
    dev, many = f"cuda:{cards[rank]}", len(cards)
    torch.cuda.set_device(dev), torch.cuda.set_per_process_memory_fraction(a.most, dev)
    if many > 1:
        dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=many)
    M, P = model(cards[rank], a.lora)
    part = {k: v for k, v in M.named_parameters() if re.search(r"\.(a|b)$", k)}
    V = [v for k, v in part.items() if int(re.search(r"layers\.(\d+)\.", k)[1]) >= a.deep]
    [v.requires_grad_(False) for v in part.values()]
    for v in V:
        v.requires_grad_(True)
        if many > 1:
            dist.broadcast(v.data, 0)
    roomy = torch.cuda.get_device_properties(dev).total_memory > 3e10
    if not roomy:  # half as fast again, but it fits
        M.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(use_reentrant=False))
    opt = torch.optim.AdamW(V, lr=a.rate, betas=(0.9, 0.99), weight_decay=0.01, fused=True)
    size = a.batch if roomy else max(1, a.batch * 3 // 8)
    seen, S, books, step, t0, said, sat, L, r = {}, defaultdict(list), {}, 0, time.time(), time.time(), time.time() if a.known else 0, [], random.Random(1000 * rank + a.seed)
    mine, had, my_books, saved = {}, defaultdict(list), {}, time.time()
    log = open(a.out / "log.jsonl", "a") if rank == 0 else None
    exam = {k: E for k, f in (("new games", a.exam), ("new layouts", a.exam_known)) if f and (E := random.Random(1).sample(R := rows(Path(f)), min(a.asked, len(R))))}

    def note(row):
        if log:
            log.write(json.dumps(row) + "\n"), log.flush()
            print(json.dumps(row), flush=True)

    def fresh():
        for folder, old, to in ((a.sights, seen, S), (Path(a.own), mine, had))[: 2 if a.own else 1]:
            for s in rows(folder, old):
                if s["game"] not in APART and not s["looking"] and "legs" in s:  # where the goal has to be looked for nobody can know the way
                    to[s["game"]].append(s)

    def batch():
        """Half of it from where it led itself to, as far as there is any: there its mistakes are"""
        pick = [(Path(a.own), my_books, r.choice(had[g][-400:])) if had and r.random() < 0.5 and (g := r.choice(list(had))) else (a.sights, books, r.choice(S[r.choice(list(S))])) for _ in range(size)]
        x = P([words(P, s, book, f, answer(s), r.random() < 0.3) for f, book, s in pick], [dull(shown(s, f, False), r) for f, _, s in pick])
        ids = x["input_ids"]
        start = P.tokenizer.convert_tokens_to_ids("<|im_start|>")
        last = (ids == start).float().cumsum(1).eq((ids == start).sum(1, keepdim=True)) & (x["attention_mask"] > 0)  # from the last speaker on: what is to be said, and the three signs before it
        x["labels"] = torch.where(last, ids, -100)
        for i in range(len(ids)):
            x["labels"][i, last[i].nonzero()[:3, 0]] = -100
        return x

    def keep():
        if rank == 0:
            torch.save({k: v.detach().half() for k, v in part.items()}, a.out / "lora.new")
            (a.out / "lora.new").replace(a.out / "lora.pt")

    fresh(), keep()
    pool = ThreadPoolExecutor(4)
    ready = [pool.submit(batch) for _ in range(6)]
    while True:
        T = torch.tensor([time.time() - t0, float((a.out / "STOP").exists()), float(time.time() - sat > a.sit * 60 and bool(exam))], device=dev)
        if many > 1:
            dist.broadcast(T, 0)  # the first one keeps the time for all
        gone, stop, sit = T.tolist()
        if stop or gone > a.hours * 3600:
            break
        if sit:
            sat, out = time.time(), {}
            for k, E in exam.items():
                f = Path(a.exam if k == "new games" else a.exam_known)
                got = [None] * many
                mine = ask(M, P, E[rank::many], f)[0]
                dist.all_gather_object(got, mine) if many > 1 else got.__setitem__(0, mine)
                texts = [None] * len(E)
                for q, G in enumerate(got):
                    texts[q::many] = G
                out[k] = marks(E, texts, f)
                if rank == 0:
                    (a.out / f"said_{step}_{k.replace(' ', '_')}.jsonl").write_text("".join(json.dumps(dict(s, said=t, wanted=s.get("legs") and answer(s))) + "\n" for s, t in zip(E, texts)))
            note(dict(step=step, minutes=round(gone / 60, 1), exam=out))
            keep()
        M.train()
        x = on(ready.pop(0).result(), dev)
        ready.append(pool.submit(batch))
        for g in opt.param_groups:
            g["lr"] = a.rate * min(1, (step + 1) / 50) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, gone / (a.hours * 3600)))))
        want, n = x.pop("labels")[:, 1:], size
        try:
            with torch.autocast("cuda", torch.bfloat16):
                deep = M.model(**x)[0][:, :-1][want != -100]  # only where something is to be said is it asked what comes next
                loss = F.cross_entropy(M.lm_head(deep).float(), want[want != -100])
            loss.backward()
            L.append(loss.item())
        except torch.OutOfMemoryError as e:  # somebody else needs the card for a while
            print("no room:", str(e)[:300], flush=True) if step % 50 == 0 else None
            loss = deep = None
            opt.zero_grad(set_to_none=True), torch.cuda.empty_cache()
            n = 0
        if many > 1 or not n:
            for v in V:
                v.grad = torch.zeros_like(v) if v.grad is None else v.grad
            flat = torch.cat([v.grad.view(-1) * n for v in V] + [torch.tensor([float(n)], device=dev)])
            if many > 1:
                dist.all_reduce(flat)
            total = flat[-1].clamp_min(1)
            at = 0
            for v in V:
                v.grad.copy_(flat[at : at + v.numel()].view_as(v) / total)
                at += v.numel()
        nn.utils.clip_grad_norm_(V, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if time.time() - said > 60:
            said = time.time()
            fresh()
            note(dict(step=step, minutes=round(gone / 60, 1), loss=round(float(np.mean(L or [0])), 4), sights=sum(map(len, S.values())), games=len(S), own=sum(map(len, had.values())), own_games=len(had)))
            L.clear()
            if time.time() - saved > 180:
                saved = time.time()
                keep()
    keep()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["learn", "ask", "gather"]), p.add_argument("sights", type=Path), p.add_argument("out", type=Path)
    p.add_argument("--home", type=Path, default=HOME), p.add_argument("--games", default="drowned_keys,errand_town,red_ridge"), p.add_argument("--brain", default=""), p.add_argument("--mind", default="", help="ask this one instead: haiku, sonnet, opus, astra, neon; local: one behind MIND_URL"), p.add_argument("--think", default="low")
    for name, usual, what in (("cards", "2", "on which cards it learns"), ("seed", 0, ""), ("deep", 18, "the layers from this one on learn"), ("lora", "", "what was learned before"), ("card", 2, ""), ("hours", 1.0, ""), ("batch", 8, ""), ("rate", 1e-4, ""), ("most", 1.0, "this share of the card's memory at most: somebody else learns there too"), ("exam", "", "sights from games nobody practises"), ("own", "", "sights from where this mind itself led the body (yard/steer.py --sights)"), ("exam-known", "", "sights from new layouts of the practised games"), ("asked", 200, "so many of each"), ("lives", 4, "for each game, when gathering"), ("single", 0, "1: only what is seen now"), ("known", 0, "1: no examination before the first step"), ("sit", 15.0, "minutes between two examinations")):
        p.add_argument(f"--{name}", type=type(usual), default=usual, help=what)
    a = p.parse_args()
    torch.set_num_threads(4)
    if a.what == "learn":
        a.lora = a.lora and str(Path(a.lora).resolve())
        learn(a)
    elif a.what == "gather":
        gather(a)
    else:
        a.out.mkdir(parents=True, exist_ok=True)
        S = random.Random(1).sample(R := rows(a.sights), min(a.asked, len(R)))
        texts, took = paid(a.mind, S, a.sights, a.think, a.single)[:2] if a.mind else ask(*model(a.card, a.lora), S, a.sights, single=a.single)
        out = marks(S, texts, a.sights)
        (a.out / "said.jsonl").write_text("".join(json.dumps(dict(s, said=t, wanted=s.get("legs") and answer(s))) + "\n" for s, t in zip(S, texts)))
        (a.out / "marks.json").write_text(json.dumps(out, indent=1))
        print(json.dumps(out["all"]), "seconds for a batch:", round(took, 2))
        [print(g, json.dumps(v)) for g, v in out.items() if g != "all"]
