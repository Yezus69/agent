"""The one learner. Many games run at once (yard/crowd.py), all of what their bodies live through ends up in one set of weights, and every minute the new weights go back to all of them.
Every card has its own games and its own learner; the learners agree on every single step, so more cards mean one brain that lives more lives.
python -m yard.learn out/ --games a,b,c --hours 1 [--from out/brain.pt]      Watch: out/log.jsonl. Stop: touch out/STOP."""
import argparse
import json
import math
import os
import pickle
import queue
import random
import sys
import threading
import time
import traceback
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from yard.home import APART
from yard.crowd import BURN, OWN, SHARP, SPAN, TRIES
from yard.player import GONE, PATCHES, ROUND, bearing, been, BACKWARD, EVENTS, FEAT, GRAIN, LONG, MOVE, NB, SIGNS, STICK, TRIED, TURNS, WORDS, Brain, filled, looker, moments, nearby, stick_goal, stick_of, tried, turn_goal
from yard.seeing import batch as looks
from yard.seeing import lesson
from yard.sight import ASINH, SINH, Core, Retina, ray_of, swing
from yard.stage import AHEAD, HOME, SEG

KEEP, USES = 10, 3  # one life in so many is never learned from; a stretch is learned from so many times at most: more only teaches it by heart
HIDE = float(os.environ.get("YARD_HIDE", 0.3))  # while learning, up to so much of every picture and of the words is hidden and so much of the map forgotten, each time another part: who knows a stretch only by heart is lost then
HOT = 110  # of so many stretches, the newest, one keeps what the player's eyes made of their pictures (33 MB each): to look at them again would take as long as all the rest of the learning
WORTH = 2.0  # how much the choice among its own ways counts, the only thing it plays by
DECISIVE = 4.0  # so much more counts for the hands a moment where the way could be opened and its own ideas would not have done it
PRICE = 0.02  # what a decision with a button down must bring at least: of two ways equally good the plainer one is learned
EYES = "/home/yezus/agent/runs/lab/worlds/20261222/night/eyes/eyes_026050k.pt"
FIELDS = ("body", "way", "yaw", "tilt", "scale", "feet", "last", "press", "aim", "sure", "goal", "next", "want", "looking", "size", "me", "tall", "front", "teach", "fore", "true", "given", "felt", "fore_known")


class Eyes:
    """The pretrained eyes. Called they only look; what they learn themselves they learn in yard/seeing.py."""

    def __init__(self, path, dev):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.core = Core(**ck["cfg"])
        self.core.load_state_dict(ck["core"])
        self.core.to(dev).eval()
        self.retina = Retina(ck["retina"], dev, ck["keep"])
        self.retina.turns = [tuple(a.to(dev) for a in q) for q in ck["turns"]]

    @torch.inference_mode()
    def __call__(self, rgb, first, tilt, scale, feet, piece=2 * (SPAN + 1)):
        """rgb (n,T+1,240,320,3): one picture more in front. -> as Player.look gives them, but for the squeezing of the pictures"""
        n, T = rgb.shape[0], rgb.shape[1] - 1
        z = torch.cat([self.retina(x) for x in rgb.flatten(0, 1).split(piece)])
        with torch.autocast("cuda", torch.bfloat16):
            v, _, *now = (torch.cat(x) for x in zip(*(self.core.view(q) for q in z.split(piece))))
            cut = lambda a: a.unflatten(0, (n, T + 1))
            v, now = cut(v)[:, 1:].flatten(0, 1), [cut(a) for a in now]
            was = [torch.cat([torch.where(first.view(n, *[1] * (a.ndim - 1)), a[:, 1:2], a[:, :1]), a[:, 1:-1]], 1).flatten(0, 1) for a in now]
            now = [a[:, 1:].flatten(0, 1) for a in now]
            ctx = torch.cat([self.core.moved(*q)[0] for q in zip(*(a.split(piece) for a in (v, *now, *was)))])
        far = now[2].float()
        eye = ray_of(self.core.spots, tilt.flatten(0, 1)[:, None]) * (far + scale.flatten(0, 1)[:, None]).clamp(-4, 6).exp()[..., None]
        return cut(z)[:, 1:].flatten(0, 1)[..., :768], ctx, eye - SINH(feet).flatten(0, 1)[:, None]


# ---- stretches of life into batches
def stored(path):
    """What Shelf.store wrote, a part at a time"""
    with open(path, "rb") as f:
        while f.peek(1):
            yield pickle.load(f)


class Shelf:
    """The last so many stretches of every game: a new game never pushes an old one out, and every game counts the same."""

    def __init__(self, room, seed=0):
        self.room, self.all, self.kept, self.exam, self.hot = room, {}, deque(maxlen=160), False, deque()
        self.r, self.books = random.Random(seed), {}

    def add(self, s):
        if s["seed"] % KEEP == 0 and not self.exam:  # some lives are never learned from, to see whether it holds
            self.kept.append(s)
        else:
            if s["game"] not in self.all:  # one game more: the others move together a little, none has to go
                self.all[s["game"]] = []
                self.all = {g: deque(d, maxlen=max(20, self.room // len(self.all))) for g, d in self.all.items()}
            self.all[s["game"]].append(s)
            if "seen" in s:
                self.hot.append(s)
                if len(self.hot) > HOT:
                    old = self.hot.popleft()
                    old.pop("seen", None), old.pop("lie", None)

    def __len__(self):
        return sum(map(len, self.all.values()))

    def store(self, path, each=100):
        """Some of every game, so that whoever goes on from here has them all in mind from the first moment. A hundred at a time, so that nobody needs room for all of them at once"""
        some = [s for d in self.all.values() for s in list(d)[:: max(1, len(d) // each)]]
        with open(path, "wb") as f:
            for i in range(0, len(some), 100):
                pickle.dump(dict(stretches=[{k: v for k, v in s.items() if k not in ("seen", "lie")} for s in some[i : i + 100]], books={s["about"]: self.books[s["about"]] for s in some[i : i + 100]}), f, protocol=5)

    def fetch(self, path):
        for old in stored(path):
            self.books.update(old["books"])
            for s in old["stretches"]:
                if not s.get("onward"):  # there "where to next" meant only the next corner: that is not learned any more
                    s["want"] = s["want"] * 0
                if not s.get("overland"):  # there a plan was a row of thumb positions and not a way over the ground
                    s["tried"] = s["tried"][:0]
                self.add(s)

    def examine(self, path, r, n):
        """An examination that stays the same (yard/examset.py) instead of some lives held back: every learner has a part of it"""
        old = pickle.load(open(path, "rb"))
        self.books.update(old["books"])
        self.kept, self.exam = deque(old["stretches"][r::n]), True

    def keep_book(self, about, book):
        """Every life has its own booklet; those of lives long forgotten go."""
        self.books[about] = book
        if len(self.books) > 1500:
            used = {s["about"] for d in [*self.all.values(), self.kept] for s in list(d)} | set(list(self.books)[-300:])
            self.books = {k: v for k, v in self.books.items() if k in used}

    def looks(self, n, dev, hands):
        """Pictures of some whole stretches, and what was true in them"""
        S, q = self.all, []
        while len(q) < n:
            s = self.r.choice(S[self.r.choice(list(S))])
            q += [s] if len(s["jpg"]) == SPAN else []
        return looks(q, dev, hands)

    def batch(self, n, kept=False):
        S = self.all
        if kept:
            S = defaultdict(list)
            for s in list(self.kept):
                S[s["game"]].append(s)
        q, fresh = [], {g: d for g in list(S) if (d := [s for s in list(S[g]) if "seen" in s and s.get("uses", 0) < USES])}
        for _ in range(n):  # every game as often as the others; of four of its stretches the one that taught least so far. Mostly what was lived through just now; of what lies longer a little, against forgetting
            pool = fresh if fresh and self.r.random() < 0.85 else S
            d = list(pool[self.r.choice(list(pool))])
            q.append(min((d[self.r.randrange(len(d))] for _ in range(4)), key=lambda s: s.get("uses", 0)))
        (b, names), first = self.pack(q), [s.get("uses", 0) == 0 for s in q]
        for i, s in enumerate(q):
            s["uses"] = s.get("uses", 0) + 1
            if "free" in s and self.r.random() < 0.5:  # it was told where to go, and it was no more than what the game wants anyway: here it learns to see that by itself
                b["given"][i, : len(s["free"])] *= torch.from_numpy(1 - s["free"])[:, None, None]  # its own picks as well: it made them while it was told
        return b, names, first

    def pack(self, pick, T=SPAN):
        n, M = len(pick), max(8, max(len(s["feat"]) for s in pick))
        have = [(s.get("seen"), s.get("lie")) for s in pick]  # taken now: the shelf may let go of it at any moment
        anew = [i for i, x in enumerate(have) if x[0] is None or x[1] is None]
        rgb = np.zeros((len(anew), T + 1, 240, 320, 3), np.uint8)
        o = dict(there=np.zeros((n, T), np.float32), live=np.zeros((n, T), np.float32), first=np.array([s["first"] for s in pick]), start=np.array([s["start"] for s in pick]), feat=np.zeros((n, M, FEAT), np.int8), spot=np.zeros((n, M, 3), np.float32), tspot=np.zeros((n, M, 3), np.float32), when=np.zeros((n, M), np.int64), map=np.full((n, T, pick[0]["map"].shape[1]), -1, np.int64))
        for k in FIELDS:
            o[k] = np.zeros((n, T, *pick[0][k].shape[1:]), np.float32)
        o.update(anew=np.array(anew, np.int64), seen=np.zeros((n, T, PATCHES, 768 + 384), np.int8), lie=np.zeros((n, T, PATCHES, 4), np.float16))
        tries = []
        for i, s in enumerate(pick):
            t, m = len(s["jpg"]), len(s["feat"])
            if i in anew:
                for j, b in enumerate([s["before"], *s["jpg"]]):
                    rgb[anew.index(i), j] = cv2.imdecode(b, cv2.IMREAD_COLOR)[:, :, ::-1]
            else:
                o["seen"][i, :t], o["lie"][i, :t] = have[i][0].numpy(), have[i][1]
            o["there"][i, :t], o["live"][i, s["burn"] : t] = 1, 1
            for k in ("feat", "spot", "tspot", "when"):
                o[k][i, :m] = s[k]
            for k in ("map", *FIELDS):
                o[k][i, :t] = s[k]
            for j, (at, free, fixed) in enumerate(s["tried"]):
                if at >= s["burn"]:
                    pads, way, *rest = (q[j][np.arange(TRIES) % len(q[j])] for q in s["tries"])
                    tries.append((i, at, pads, np.concatenate([way, np.full((*way.shape[:2], 6 - way.shape[-1]), np.nan)], -1), *rest, free, fixed))  # how well one saw was not written down at first
        self.r.shuffle(tries)
        # its life so far, for the foresight to look up its own earlier ways: column c is the moment base + c
        P, H = (BACKWARD + 1) * GRAIN, (BACKWARD + 2) * GRAIN + T + -T % GRAIN
        base = o["start"] - o["start"] % GRAIN - P
        o.update(trail_base=base, trail_first=np.zeros(n, np.int64), trail_way=np.zeros((n, H, 3), np.float32), trail_yaw=np.zeros((n, H), np.float32), trail_pads=np.zeros((n, H, 4 + NB), np.int8), trail_felt=np.zeros((n, H, 3), np.float16), trail_state=np.zeros((n, H // GRAIN, pick[0]["diary"].shape[-1]), np.float16))
        for i, s in enumerate(pick):
            q = s.get("trail") or dict(first=s["start"], way=s["way"], yaw=s["yaw"], pads=np.round(s["press"] * 100).astype(np.int8), felt=s["felt"][:, :3])  # an old stretch knows no more than itself
            c = q["first"] - base[i]
            o["trail_first"][i] = q["first"]
            for k in ("way", "yaw", "pads", "felt"):
                o["trail_" + k][i, c : c + len(q[k])] = q[k]
            if "state" in q:
                o["trail_state"][i, c // GRAIN : c // GRAIN + len(q["state"])] = q["state"]
        E = max(1, max(len(s["diary_t"]) for s in pick))
        o.update(diary=np.zeros((n, E, 2, pick[0]["diary"].shape[-1]), np.float16), diary_at=np.zeros((n, E, 5), np.float32), diary_t=np.zeros((n, E), np.int64), diary_there=np.zeros((n, E), bool))
        for i, s in enumerate(pick):
            e = len(s["diary_t"])
            o["diary"][i, :e], o["diary_at"][i, :e], o["diary_t"][i, :e], o["diary_there"][i, :e] = s["diary"], s["diary_at"], s["diary_t"], True
        o["some"] = np.float32(bool(tries))
        tries = tries[: 28 * n] or [(0, 0, np.zeros((TRIES, AHEAD, 18), np.int8), np.zeros((TRIES, AHEAD // SEG, 6)), np.zeros((TRIES, AHEAD // SEG, 4)), np.zeros(TRIES), np.zeros(TRIES, bool), -1, 1)]
        o.update(try_at=np.array([x[:2] for x in tries]), try_free=np.array([x[7:9] for x in tries]), try_pads=np.stack([x[2] for x in tries]), **{k: np.stack([x[j] for x in tries]).astype(np.float32) for j, k in ((3, "try_way"), (4, "try_events"), (5, "try_worth"), (6, "try_own"))})
        if self.exam:  # where the goal and the next step truly are, as crowd.place_told would tell it
            o["told"] = np.zeros((n, T, 2, 4), np.float32)
            for i, s in enumerate(pick):
                (a, b), d = s["front"].T[:, None], (np.stack([s["goal"], s["next"]]) - s["me"]) / s["tall"].reshape(1, -1, 1)
                o["told"][i, : len(s["jpg"])] = np.stack([-b * d[..., 0] + a * d[..., 2], a * d[..., 0] + b * d[..., 2], d[..., 1], (s["want"] > 0) * np.ones((2, 1))], -1).transpose(1, 0, 2)
        U, G = max(1, max(len(s["sign"]) for s in pick)), max(len(s["sign_line"]) for s in pick)
        o.update(sight=np.full((n, T, 2), -1, np.int64), sign=np.zeros((n, U, WORDS), np.float16), sign_line=np.full((n, G, SIGNS), -1, np.int64), sign_at=np.zeros((n, G, SIGNS, 4), np.float32), page=np.full((n, T), -1, np.int64), hint=np.zeros((n, max(1, max(len(s.get("hint", ())) for s in pick)), WORDS), np.float16), hint_line=np.full((n, G, NB), -1, np.int64))
        o.update(words=np.zeros((n, LONG, WORDS), np.float32), read=np.zeros((n, LONG), bool), means=np.zeros((n, NB, WORDS), np.float32), used=np.zeros((n, NB), np.float32))
        for i, s in enumerate(pick):
            o["sight"][i, : len(s["sight"])], o["sign"][i, : len(s["sign"])], o["page"][i, : len(s["page"])] = s["sight"], s["sign"], s["page"]
            o["sign_line"][i, : len(s["sign_line"])], o["sign_at"][i, : len(s["sign_at"])] = s["sign_line"], s["sign_at"]
            if len(s.get("hint", ())):
                o["hint"][i, : len(s["hint"])], o["hint_line"][i, : len(s["hint_line"])] = s["hint"], s["hint_line"]
            words, o["means"][i], o["used"][i] = self.books[s["about"]]
            o["used"][i, s.get("named", [])] = 1
            o["words"][i, : len(words)], o["read"][i, : len(words)] = words, True
        every = {x: v for s in pick for x, v in zip(s["names"], s["called"])}  # all names in this batch, each once
        rank = {x: j for j, x in enumerate(every)}
        calls = [np.stack([np.full(len(at), i), at[:, 0], at[:, 1], [rank[s["names"][j]] for j in at[:, 2]], at[:, 3]], 1) for i, s in enumerate(pick) if len(at := np.stack([np.repeat(np.arange(len(s["calls"])), s["calls"].shape[1]), *s["calls"].reshape(-1, 3).T], 1)[s["calls"].reshape(-1, 3)[:, 0] >= 0])]
        calls = np.concatenate(calls) if calls else np.zeros((0, 5), np.int64)
        o["names"], o["calls"] = np.stack(list(every.values())) if every else np.zeros((1, WORDS), np.float16), calls[np.random.permutation(len(calls))[:3000]].astype(np.int64)
        out = {k: torch.from_numpy(np.asarray(v)) for k, v in o.items()}
        out["rgb"] = torch.from_numpy(rgb)
        return {k: v.pin_memory() for k, v in out.items()}, [s["game"] for s in pick]


# ---- what is learned
def seen_from(pads, was, now):
    """Ways over the ground (R,...,2+), said against the way the picture looked at one moment, as one says them who looks another way: was, now (R,2): where the picture looked then and looks now"""
    c, s = (was * now).sum(-1), was[:, 0] * now[:, 1] - was[:, 1] * now[:, 0]  # how far to the right of then it looks now
    c, s = (q.view(-1, *[1] * (pads.ndim - 2)) for q in (c, s))
    x, y = pads[..., 0], pads[..., 1]
    return torch.cat([(x * c - y * s)[..., None], (x * s + y * c)[..., None], pads[..., 2:]], -1)


def laid(q, ways, used):
    """How unlikely ways (R,K,MOVE*SEG,4+NB) were for the hands -> for every stretch (R,K,MOVE): stick, view, buttons"""
    part = ways.unflatten(2, (MOVE, SEG))
    aim, turn, down = stick_goal(part[..., 0].mean(-1), part[..., 1].mean(-1)), turn_goal(part[..., 2:4].mean(-2)), moments(ways)
    return -(aim * q["stick"].float().log_softmax(-1)).sum(-1), -(turn * q["view"].float().log_softmax(-1)).sum((-1, -2)), (-q["press"].float().log_softmax(-1).gather(-1, down[..., None])[..., 0] * used[:, None, None]).sum(-1)


def obey(brain, o, b, L, N, best=4):
    """Hands: go where one is pointed, press what one is asked for. Of all the ways really tried at one moment some come nearest to any place one could name, and in some a button went down soon:
    so every moment shows how to get to many places and what it is to press this now, whatever the game wanted there"""
    (i, ask), (free, fixed), dev = b["try_at"].unbind(-1), b["try_free"].unbind(-1), b["try_at"].device
    t = free.clamp_min(0)
    pads = seen_from(b["try_pads"].float() / 100, b["front"][i, ask], b["front"][i, t])
    R, S = pads.shape[:2]
    tall, me, front = b["tall"][i, t].view(R, 1, 1), b["me"], b["front"]
    turned = lambda v, f: torch.stack([-f[..., 1] * v[..., 0] + f[..., 0] * v[..., 2], f[..., 0] * v[..., 0] + f[..., 1] * v[..., 2], v[..., 1]], -1)  # metres in the world -> right, forward, up
    f, w = front[i, ask][:, None, None], b["try_way"][..., :3]
    world = torch.stack([-f[..., 1] * w[..., 0] + f[..., 0] * w[..., 1], w[..., 2], f[..., 0] * w[..., 0] + f[..., 1] * w[..., 1]], -1) * tall[..., None] + (me[i, ask] - me[i, t])[:, None, None]
    stood = turned(world, front[i, t][:, None, None]) / tall[..., None]  # (R,S,L,3): where each way had come to, as the body sees it when it chooses
    late = torch.arange(1, AHEAD // SEG + 1, device=dev) * SEG > fixed[:, None] + 1  # by then what was chosen shows
    reach = stood[:, :, -1].norm(dim=-1).amax(1).clamp_min(0.1)[:, None]
    # places: something in the picture, anywhere around, where one of the ways came to or beyond it, the next step of the game
    r = lambda *s: torch.rand(*s, device=dev)
    seen = turned(b["true"][i, t] - me[i, t][:, None], front[i, t][:, None]) / tall
    far = seen.norm(dim=-1)
    pick = torch.where((far > 1) & (far < 40), r(R, seen.shape[1]), -1).argmax(-1)
    a, d = r(R) * 2 * math.pi, torch.where(r(R) < 0.15, r(R) * 0.5, torch.exp(r(R) * math.log(40)) * 0.8)  # now and then: stay here
    step = turned(b["next"][i, t] - me[i, t], front[i, t]) / tall[:, 0]
    to = torch.stack([seen[torch.arange(R, device=dev), pick], torch.stack([d * a.sin(), d * a.cos(), 0 * d], -1), stood[torch.arange(R, device=dev), torch.randint(S, (R,), device=dev), -1] * (1 + 2 * r(R, 1) * (r(R, 1) < 0.5)), step], 1)
    G = to.shape[1]
    off = (stood[:, None] - to[:, :, None, None]).norm(dim=-1)  # (R,G,S,L)
    events = b["try_events"]
    held = (pads[..., 4:] > 0.5).mul(b["used"][i][:, None, None]).sum((-1, -2)) + pads[..., 2:4].abs().sum((-1, -2)) / 2
    value = -(off * late[:, None, None]).sum(-1) / late.sum(-1)[:, None, None] / (0.06 * reach + 0.03)[..., None] - (4 * events[..., 2].amax(-1) + 2 * events[..., 1].amax(-1) + PRICE / SHARP * held)[:, None]
    nearer = to.norm(dim=-1) - off[..., -1].amin(-1)
    alive = events[..., 2].amax(-1) == 0
    ok = ((nearer > 0.4 * reach) | (off[..., -1].amin(-1) < 0.5)) & (free >= 0)[:, None] & (b["some"] > 0)
    ok[:, 3] &= b["want"][i, t] > 0
    top = value.softmax(-1).topk(best)  # the few that come nearest stand for all
    w = top.values / top.values.sum(-1, keepdim=True) * ok[..., None]
    at = fixed[:, None] + torch.arange(MOVE * SEG, device=dev)
    ways = pads.gather(2, at.clamp_max(AHEAD - 1)[:, None, :, None].expand(-1, S, -1, pads.shape[-1]))
    known = (at[:, SEG - 1 :: SEG] < AHEAD).float()[:, None]
    chosen = ways.gather(1, top.indices.flatten(1)[..., None, None].expand(-1, -1, *ways.shape[2:]))
    c, s = (torch.randn(R, G, device=dev) * 0.05).cos(), (torch.randn(R, G, device=dev) * 0.05).sin()  # nobody points exactly
    shown = torch.stack([to[..., 0] * c - to[..., 1] * s, to[..., 0] * s + to[..., 1] * c, to[..., 2]], -1) * torch.exp(torch.randn(R, G, 1, device=dev) * 0.1)
    # two buttons that went down in some of the ways within the next nine tenths of a second, and of those ways the two that did best with it, half of the time together with the place they led to
    means, used = b["means"][i], b["used"][i]
    down = moments(ways)[:, :, :3] > 0  # (R,S,3,NB)
    soon = torch.where(down.any(2) & alive[..., None] & (used > 0)[:, None], 0.5 ** down.float().argmax(2), 0.0)
    some = soon.amax(1)
    asked = torch.multinomial(some + 1e-9, 2, replacement=True)  # (R,2)
    good = (b["try_worth"][..., None] / SHARP).exp().clamp(1e-6, 1e6) * soon + 1e-12 * r(R, S, NB)
    those = good.gather(2, asked[:, None].expand(-1, S, -1)).topk(2, 1).indices.transpose(1, 2).flatten(1)  # (R,4)
    button = asked.repeat_interleave(2, 1)
    can = (soon[torch.arange(R, device=dev)[:, None], those, button] > 0) & (free >= 0)[:, None] & (b["some"] > 0)
    with_place = (r(R, 4) < 0.5)[..., None]
    chosen = torch.cat([chosen, ways.gather(1, those[..., None, None].expand(-1, -1, *ways.shape[2:]))], 1)
    ends = stood[:, :, -1].gather(1, those[..., None].expand(-1, -1, 3))
    want = torch.cat([torch.zeros(R, G * best, NB, device=dev), F.one_hot(button, NB).float()], 1)
    with torch.autocast("cuda", torch.bfloat16):
        goto = torch.cat([brain.places(shown).repeat_interleave(best, 1), brain.places(ends) * with_place], 1)
        q = brain.moves(o["mind"][i, t], brain.deeds(chosen[:, :, : -SEG], means, used), goto, want, torch.einsum("rkb,rbd->rkd", want, brain.deed(means)), o["ground"])
    parts = [(e * known).sum(-1) / known.sum(-1).clamp_min(1) for e in laid(q, chosen, used)]
    stick, view, press = (e[:, : G * best].unflatten(1, (G, best)) * w for e in parts)
    L["obey"] = 0.4 * (stick + press).sum() / ok.sum().clamp_min(1) + 0.2 * view[:, 3].sum() / ok[:, 3].sum().clamp_min(1)  # the teacher looks toward the next step of the game: only where that is the place shown does it say where to look
    L["press as asked"] = 0.2 * ((parts[0] + parts[2])[:, G * best :] * can).sum() / can.sum().clamp_min(1)
    with torch.no_grad():  # does it go there? The way of the stick against that of the best way, where one has to turn; and what running straight at the place would do
        N["obey: stick"], N["obey: presses"] = (stick.sum() / ok.sum().clamp_min(1)).item(), (press.sum() / ok.sum().clamp_min(1)).item()
        bearing = lambda x, y: torch.atan2(x, y)
        apart = lambda p, q: ((p - q + math.pi) % (2 * math.pi) - math.pi).abs() * 180 / math.pi
        first = chosen[:, : G * best].unflatten(1, (G, best))[:, :, 0, :SEG, :2].mean(2)
        should, was = bearing(*first.unbind(-1)), b["press"][i, t]
        does = bearing(*stick_of(q["stick"].float()[:, : G * best : best, 0].softmax(-1)))
        p = q["press"].float()[:, G * best :, 0].softmax(-1)[..., 1:].sum(-1) * (used > 0)[:, None]  # (R,4,NB): is it down in the next three tenths of a second?
        its = p.gather(-1, button[..., None])[..., 0]
        rest = (p.sum(-1) - its) / (used.sum(-1, keepdim=True) - 1).clamp_min(1)
        if can.any():
            N["asked for a button: chance that it goes down at once"], N["and every other one"] = its[can].mean().item(), rest[can].mean().item()
        go = ok & (first.norm(dim=-1) > 0.3) & (was[:, :2].norm(dim=-1) > 0.3)[:, None] & (apart(should, bearing(was[:, 0], was[:, 1])[:, None]) > 30)
        for name, k in (("any place", slice(0, 3)), ("the next step", slice(3, 4))):
            m = go[:, k]
            if m.any():
                N[f"obey: turns found to {name}"] = ((apart(does[:, k], should[:, k]) < 30) & m).sum().item() / m.sum().item()
                N[f"obey: turns to {name} straight at it"] = ((apart(bearing(to[:, k, 0], to[:, k, 1]), should[:, k]) < 30) & m).sum().item() / m.sum().item()


def whole(brain, o, b, L, N):
    """Hands: lay down whole moves, as those did that turned out well when many were tried at one and the same moment"""
    (i, ask), (free, fixed) = b["try_at"].unbind(-1), b["try_free"].unbind(-1)
    ok = free >= 0
    sure = (b["sure"][i, free.clamp_min(0)] * ok * b["some"]).float()
    pads, end = seen_from(b["try_pads"].float() / 100, b["front"][i, ask], b["front"][i, free.clamp_min(0)]), MOVE * SEG
    R, S = pads.shape[:2]
    at = fixed[:, None] + torch.arange(end, device=pads.device)
    ways = pads.gather(2, at.clamp_max(AHEAD - 1)[:, None, :, None].expand(-1, S, -1, pads.shape[-1]))  # what was free to choose in each of them
    known = (at[:, SEG - 1 :: SEG] < AHEAD).float()[:, None]
    means, used = b["means"][i], b["used"][i]
    with torch.autocast("cuda", torch.bfloat16):
        q = brain.moves(o["mind"][i, free.clamp_min(0)], brain.deeds(ways[:, :, : end - SEG], means, used), around=o["ground"])
    (nll, view, press), down = laid(q, ways, used), moments(ways)
    worth = b["try_worth"] - PRICE * ((ways[..., 4:] > 0.5) * used[:, None, None]).sum((-1, -2))
    gains, own = b["try_events"][..., 0].amax(-1) > 0, b["try_own"] > 0
    opens = gains.any(-1) & ((gains & own).sum(-1) < 0.5 * own.sum(-1))  # here somebody brings the game forward and it would not, or only by luck: on such moments hangs the whole game. All who did it count about the same: what they have in common is what did it
    sure = sure * (1 + (DECISIVE - 1) * opens)
    w = (worth / torch.where(opens, 2.0, SHARP)[:, None]).masked_fill(opens[:, None] & ~gains, -1e4).softmax(-1)  # and those who did not do it are no example at all
    mean = lambda e: (((e * known).sum(-1) / known.sum(-1).clamp_min(1) * w).sum(-1) * sure).sum() / sure.sum().clamp_min(1)
    L["whole moves"] = 0.4 * (mean(nll) + 0.5 * mean(view) + mean(press))
    with torch.no_grad():
        N["whole moves: stick"], N["whole moves: presses"] = mean(nll).item(), mean(press).item()
        top = worth.argmax(-1)
        row = torch.arange(R, device=pads.device)
        p, a = q["press"].float().softmax(-1)[row, top, 0, :, 1:].sum(-1), down[row, top, 0] > 0  # is a button wanted in the very next stretch?
        known_ = (used > 0) & (sure[:, None] > 0)
        if (a & known_).any() and (~a & known_).any():
            N["whole moves: chance of a press where the best way has one"], N["whole moves: and where it has none"] = p[a & known_].mean().item(), p[~a & known_].mean().item()
        N["whole moves: moments that open the way and it would not"] = opens.float().mean().item()
        likes = -(((nll + 0.5 * view + press) * known).sum(-1) / known.sum(-1).clamp_min(1)).float()  # how much each of the tried ways is to the hands' liking
        real = b["try_worth"] > -100
        if split := [j for j in range(R) if sure[j] > 0 and (gains[j] & real[j]).any() and (~gains[j] & real[j]).any()]:
            N["whole moves: likes those better that bring the game forward (0.5: no idea)"] = float(np.mean([(likes[j][gains[j] & real[j]][:, None] > likes[j][~gains[j] & real[j]][None]).float().mean().item() for j in split]))
        if opens.any():
            N["whole moves: presses there"] = (((press * known).sum(-1) / known.sum(-1).clamp_min(1) * w).sum(-1) * opens).sum().item() / opens.sum().item()


def hints_at(b, i, at):
    """What the screen said that each button does, at the moments `at` of the stretches i -> (R, NB, WORDS)"""
    page = b["page"][i, at]
    line = b["hint_line"][i, page.clamp_min(0)]
    return b["hint"][i[:, None], line.clamp_min(0)].float() * ((line >= 0) & (page >= 0)[:, None])[..., None]


def looked(eyes, b):
    """What there was to be seen in every picture, as the player wrote it down when it saw it (yard/crowd.py: sensed); where it did not the pictures are looked at again"""
    T, i, z, lie = b["there"].shape[1], b["anew"], b["seen"].flatten(0, 1), b["lie"].flatten(0, 1).float()
    z, ctx, place = z[..., :768].to(torch.bfloat16) / 10, (z[..., 768:] * (lie[..., 3:] / 127)).to(torch.bfloat16), lie[..., :3].clone()
    if len(i):
        row = (i[:, None] * T + torch.arange(T, device=i.device)).flatten()
        for a, x in zip((z, ctx, place), eyes(b["rgb"], *(b[k][i] for k in ("first", "tilt", "scale", "feet")))):
            a[row] = x.to(a.dtype)
    return z, ctx, place


def think(brain, eyes, b):
    """-> what the brain says at every tick of the batch, and where the places of its map truly are"""
    n, T = b["there"].shape
    b["given"] = filled(b["given"])
    z, ctx, place = looked(eyes, b)
    t = b["start"][:, None] + torch.arange(T, device=z.device)
    line, there = b["map"].clamp_min(0), b["map"] >= 0
    if hide := HIDE * torch.is_grad_enabled():
        much = lambda *s: torch.rand(n, *[1] * len(s), device=z.device) * hide > torch.rand(n, *s, device=z.device)  # for every stretch another share
        there = there & ~much(b["feat"].shape[1]).gather(1, line.flatten(1)).view_as(line)
        gone_ = much(T, PATCHES).flatten(0, 1)[..., None]
        z, ctx = (z + 0.15 * torch.randn_like(z)).masked_fill(gone_, 0), ctx.masked_fill(gone_, 0)
        b["read"], b["sign_line"] = b["read"] & ~much(b["read"].shape[1]), b["sign_line"].masked_fill(much(*b["sign_line"].shape[1:]), -1)
    get = lambda a: a.gather(1, line.flatten(1)[..., None].expand(-1, -1, a.shape[-1])).unflatten(1, (T, -1))
    seen = get(b["feat"]).flatten(0, 1).float() / 40
    spot = swing(get(b["spot"]) - b["way"][:, :, None], b["yaw"][:, :, None]).flatten(0, 1)
    age = (t[:, :, None] - get(b["when"][..., None])[..., 0]).flatten(0, 1)
    with torch.autocast("cuda", torch.bfloat16):
        page = b["page"].clamp_min(0)
        word = b["sign_line"].gather(1, page[..., None].expand(-1, -1, SIGNS))  # which words stand on the screen at every tick
        at = b["sign_at"].gather(1, page[..., None, None].expand(-1, -1, SIGNS, 4)).flatten(0, 1)
        said = brain.words(b["sign"].float())
        said = said.gather(1, word.clamp_min(0).flatten(1)[..., None].expand(-1, -1, said.shape[-1])).unflatten(1, (T, SIGNS)).flatten(0, 1)
        does = brain.hint(b["hint"].float())  # what the screen says that each button does now
        its = b["hint_line"].gather(1, page[..., None].expand(-1, -1, NB))
        does = does.gather(1, its.clamp_min(0).flatten(1)[..., None].expand(-1, -1, does.shape[-1])).unflatten(1, (T, NB)) * ((its >= 0) & (b["page"] >= 0)[..., None])[..., None]
        was = t[:, :, None] - torch.as_tensor(GONE, device=z.device)  # where it was so far in this life, at every tick
        gone, lived_ = swing(b["trail_way"].gather(1, (was - b["trail_base"][:, None, None]).clamp(0, b["trail_way"].shape[1] - 1).flatten(1)[..., None].expand(-1, -1, 3)).unflatten(1, (T, -1)) - b["way"][:, :, None], b["yaw"][:, :, None]).flatten(0, 1), (was >= torch.maximum(b["trail_first"], b["trail_base"])[:, None, None]).flatten(0, 1)
        visited = torch.cat([been(*x) for x in zip(torch.cat([place, spot], 1).split(160), gone.split(160), lived_.split(160))])
        parts = z.to(ctx.dtype), ctx, place, seen, spot, age, there.flatten(0, 1), said, at, ((word >= 0) & (b["page"] >= 0)[..., None]).flatten(0, 1), visited
        old = ((b["live"].flatten() == 0) | (torch.arange(n * T, device=z.device) % 2 == random.randrange(2))) & torch.is_grad_enabled()  # moments that are only there to be remembered, and every other one, for it looks much like its neighbour: what was seen then is laid out, but nothing is learned from how
        if old.any() and not old.all():
            with torch.no_grad():
                far = brain.scene(*(x[old] for x in parts))
            near = brain.scene(*(x[~old] for x in parts))
            scene, have = (torch.zeros(len(old), *p.shape[1:], dtype=p.dtype, device=p.device).index_put((old.nonzero()[:, 0],), q).index_put((((~old).nonzero()[:, 0]),), p) for p, q in zip(near, far))
        else:
            scene, have = brain.scene(*parts)
        k = torch.arange(T, device=z.device)
        mask = ((k[:, None] >= k[None]) & (k[:, None] - k[None] < brain.span))[None, None, None] & (b["there"][:, None, None, None] > 0)
        press = b["press"][..., 4:]  # what is pressed while this is thought, and what was before
        down = torch.stack([press, F.pad(press, (0, 0, 1, 0))[:, :-1]], -1)
        out = brain(scene, have, b["body"], b["last"], down, b["given"], b["words"], b["read"], b["means"], b["used"], k, k, mask | torch.eye(T, dtype=torch.bool, device=z.device), None,
                    (torch.cat([b["way"], b["yaw"][..., None].sin(), b["yaw"][..., None].cos()], -1), t), (b["diary"], b["diary_at"], b["diary_t"], b["diary_there"]), does)
        out["around"] = scene[:, :-SIGNS], torch.cat([place, spot], 1), have[:, :-SIGNS], gone, lived_  # everything around at every tick (n*T), and where it lies: the ground on which the foresight looks
    return out, get(b["tspot"]), there


def lived(brain, o, b, i, at, play=True):
    """Its own earlier ways as the player looks them up (yard/player.py: recall), at the moments `at` of the stretches i. While learning, sometimes others in the place of some of them: what was tried out at some other moment of the same stretch. So it learns to go by what it knows of a place, whoever found it out"""
    n, T = b["there"].shape
    dev, L, tick = i.device, AHEAD // SEG, torch.arange(T, device=i.device)
    state = o["mind"][:, :, : brain.free].float().mean(2).detach()
    now, first = b["start"][i] + at, torch.maximum(b["trail_first"], b["start"] * 0)[i]
    S = b["trail_state"].float()
    when = b["start"][:, None] + tick
    c = (when - b["trail_base"][:, None]) // GRAIN
    row = torch.arange(n, device=dev)[:, None].expand(-1, T)
    ok = (when % GRAIN == 0) & (b["there"] > 0)
    S[row[ok], c[ok]] = state[ok]  # what it thinks of these moments by now
    trail = dict(way=b["trail_way"], yaw=b["trail_yaw"], pads=b["trail_pads"], felt=b["trail_felt"], state=S)
    base, H = b["trail_base"][i], b["trail_way"].shape[1]
    pads, place, turn, came, age, then, have, alike = tried(looker(trail, lambda s: (s - base[:, None]).clamp(0, H - 1), i), first, now)
    if play and len(b["try_at"]) > 8:
        R, (oi, oat) = len(i), b["try_at"].unbind(-1)
        same = (oi[None] == i[:, None]) & ((oat[None] - at[:, None]).abs() >= 3) & (b["some"] > 0)
        near = -((b["way"][oi, oat][None] - b["way"][i, at][:, None]).norm(dim=-1) / 3) - torch.rand(R, len(oi), device=dev).clamp_min(1e-6).log().neg().log()  # drawn by chance, the nearer the likelier
        k = min(7, len(oi))
        pick = near.masked_fill(~same, -1e9).topk(k, 1).indices
        use = same.gather(1, pick) & (torch.rand(R, 1, device=dev) < 0.5) & (torch.arange(k, device=dev) < torch.randint(1, k + 1, (R, 1), device=dev))
        w = torch.randint(TRIES, (R, k), device=dev)
        p, e = b["try_way"][pick, w][..., :3], b["try_events"][pick, w][..., [0, 1, 2]].clamp(0, 1).ceil()
        there_ = b["way"][i[:, None], oat[pick]]
        yaw_ = b["yaw"][i[:, None], oat[pick]]
        p = torch.cat([torch.zeros_like(p[:, :, :1]), p], 2)
        world = there_[:, :, None] + swing(p.flatten(0, 1), -yaw_.flatten()[:, None]).unflatten(0, (R, k))
        p = swing((world - b["way"][i, at][:, None, None]).flatten(1, 2), b["yaw"][i, at][:, None]).unflatten(1, (k, L + 1))
        e = (e - F.pad(e, (0, 0, 1, 0))[:, :, :-1]).clamp_min(0) * (torch.rand(R, k, 1, 3, device=dev) > 0.1)  # one does not always notice
        put = lambda a, x: torch.cat([a[:, :4], torch.where(use.view(R, k, *[1] * (a.ndim - 2)), x.to(a.dtype), a[:, 4 : 4 + k]), a[:, 4 + k :]], 1)
        run = b["try_pads"][pick, w].float() / 100
        run = torch.cat([swing(run[..., :3], (b["yaw"][i, at][:, None] - yaw_)[..., None])[..., :2], run[..., 2:]], -1)
        pads, place, turn, came = put(pads, run), put(place, p), put(turn, yaw_ - b["yaw"][i, at][:, None]), put(came, e)
        age, then, have = put(age, (oat[pick] - at[:, None]).abs().float()), put(then, state[i[:, None], oat[pick]]), put(have, use[:, :, None].expand(-1, -1, L))
    with torch.autocast("cuda", torch.bfloat16):
        return brain.deeds(pads, b["means"][i], b["used"][i]), place, turn, came, age, then, have, alike


def losses(brain, o, b, tspot, there):
    """-> the parts of what is to be made small, plain numbers to watch, and how well each life of the batch went"""
    (n, T), dev = b["there"].shape, b["there"].device
    live = b["live"]
    w = b["sure"] * live
    W = w.sum().clamp_min(1)
    (steer, turn, press), L, N = b["aim"].split((STICK, 2 * TURNS, NB), -1), {}, {}
    # hands: do what turned out well
    stick = -(steer * o["stick"].float().log_softmax(-1)).sum(-1)
    L["stick"] = 0.3 * (stick * w).sum() / W  # these three heads steer only as long as the hands have not learned whole moves: later they only tell the mind what was good
    L["view"] = 0.1 * (-(turn.unflatten(-1, (2, TURNS)) * o["view"].float().log_softmax(-1)).sum((-1, -2)) * w).sum() / W
    use = b["used"][:, None].expand(-1, T, -1)
    L["button"] = 0.3 * ((F.binary_cross_entropy_with_logits(o["button"].float(), press, reduction="none") * use).sum(-1) * w).sum() / W
    then = b["try_at"][:, 0] * T + b["try_free"][:, 0].clamp_min(0)
    o["ground"] = nearby([x[then] for x in o["around"][:3]])  # what lay around when it chose
    whole(brain, o, b, L, N)
    obey(brain, o, b, L, N)
    L["fore"] = 0.1 * ((F.binary_cross_entropy_with_logits(o["fore"].float(), b["fore"], reduction="none") * b["fore_known"]).sum(-1) * live).sum() / live.sum().clamp_min(1)
    L["felt"] = 0.1 * (F.binary_cross_entropy_with_logits(o["felt"].float(), b["felt"].clamp(0, 1), reduction="none").sum(-1) * live).sum() / live.sum().clamp_min(1)
    # mind: point at what is wanted and at the next step, on the picture or in the map
    places = torch.cat([b["true"], tspot], 2)  # where every patch and every place of the map truly is, in metres
    have = torch.cat([b["true"].abs().amax(-1) < 800, there], 2)
    with torch.no_grad():
        hits = []
        for key, size in (("goal", b["size"]), ("next", torch.zeros_like(b["size"]))):
            g = b[key][:, :, None]
            far = (b[key] - b["me"]).norm(dim=-1)[..., None]
            flat = (places[..., [0, 2]] - g[..., [0, 2]]).norm(dim=-1)
            up = (places[..., 1] - g[..., 1] - size[..., 1:2] / 2).abs() - size[..., 1:2] / 2
            s = b["tall"][..., None] / 1.7
            wide = size[..., [0, 2]].amax(-1, keepdim=True)
            hit = have & (flat < s * 0.5 + 0.3 * wide + 0.03 * far) & (up < s * 0.6 + 0.03 * far)
            away = (flat + up.clamp_min(0)).masked_fill(~have, 1e6)  # the one place known that lies nearest to it, if it is near at all
            least = away.min(-1, keepdim=True)
            hit = hit.scatter(-1, least.indices, hit.gather(-1, least.indices) | (least.values < s * 1.5 + 0.6 * wide + 0.06 * far))
            seen = b["sight"][..., len(hits), None]  # and the patch that shows it
            hit = hit.scatter(-1, seen.clamp_min(0), hit.gather(-1, seen.clamp_min(0)) | (seen >= 0))
            if key == "goal":
                hit &= b["looking"][..., None] < 0.5
            hits.append(torch.cat([hit, ~hit.any(-1, keepdim=True)], -1))
        hit = torch.stack(hits, 2)
    m = live * b["want"]
    some, point = (~hit[..., -1]).float(), o["point"].float()  # whether it is anywhere is one question, where it is another
    where = -torch.logsumexp(point[..., :-1].log_softmax(-1).masked_fill(~hit[..., :-1], -1e4), -1) * some
    rare = m[..., None] * (1 + 2 * some * ~hit[..., :PATCHES].any(-1))  # that it is somewhere where one has seen it before, but not in the picture now, is so rare that it counts more: else one only learns to point into the picture
    L["point"] = 2.0 * ((where + F.binary_cross_entropy_with_logits(-point[..., -1], some, reduction="none")) * rare).sum() / rare.sum().clamp_min(1)
    # and which way round it lies, above all where it is neither in sight nor in mind
    d, (a, c) = torch.stack([b["goal"], b["next"]], 2) - b["me"][:, :, None], b["front"][:, :, None].unbind(-1)
    turn_ = torch.atan2(-c * d[..., 0] + a * d[..., 2], a * d[..., 0] + c * d[..., 2]) / (2 * math.pi) * ROUND % ROUND
    lo = turn_.floor().long() % ROUND
    ways_ = torch.zeros(*turn_.shape, ROUND, device=dev).scatter_(-1, lo[..., None], (1 - turn_ % 1)[..., None]).scatter_add_(-1, ((lo + 1) % ROUND)[..., None], (turn_ % 1)[..., None])
    off = m[..., None] * (d[..., [0, 2]].norm(dim=-1) > b["tall"].view(n, T, 1)) * torch.stack([(b["looking"] < 0.5).float(), torch.ones_like(m)], -1) * (1 - 0.7 * some)
    L["which way"] = 0.5 * (-(ways_ * o["round"].float().log_softmax(-1)).sum(-1) * off).sum() / off.sum().clamp_min(1)
    with torch.no_grad():
        says_, _ = bearing(o["round"])
        good, own_ = torch.cos(says_ - turn_ * 2 * math.pi / ROUND) > 0.866, (b["given"][..., :2, :] == b["given"][..., 2:, :]).all(-1)
        for j, key in enumerate(("goal", "next step")):
            if (q := (off[..., j] > 0.5) & own_[..., j]).any():
                N[f"which way: {key}, unseen, right within 30 degrees (chance: 0.17)"] = good[..., j][q].float().mean().item()
    # names: which name a thing has, and where on the picture a name is to be found
    i, at, patch, name, marks = b["calls"].unbind(-1)
    if len(i) and len(b["names"]) > 1:
        with torch.autocast("cuda", torch.bfloat16):
            says = brain.call(brain.words(b["names"].float()))
        says, keys = F.normalize(says.float(), dim=-1), o["key"][i, at]
        sure = brain.strict.exp()
        which, where = keys.gather(1, patch[:, None, None].expand(-1, 1, keys.shape[-1]))[:, 0] @ says.T * sure, torch.einsum("rpc,rc->rp", keys, says[name]) * sure
        L["names"] = 0.1 * (F.cross_entropy(which, name) + F.cross_entropy(where, patch))
        if (known := marks >= 0).any():  # what the thing there does to one
            does, is_ = brain.does(keys.gather(1, patch[:, None, None].expand(-1, 1, keys.shape[-1]))[:, 0][known]), ((marks[known, None] >> torch.arange(3, device=dev)) & 1).float()
            L["does"] = 0.1 * F.binary_cross_entropy_with_logits(does.float(), is_)
            with torch.no_grad():
                for j, k in enumerate(("does good", "hurts", "can be used")):
                    yes, no = does[is_[:, j] > 0, j], does[is_[:, j] == 0, j]
                    if len(yes) and len(no):
                        N[f"sees what a thing does: {k} (0.5: no idea)"] = (yes[:, None] > no[None]).float().mean().item()
        with torch.no_grad():
            N["names it right"] = (which.argmax(-1) == name).float().mean().item()
            p = where.argmax(-1)
            N["finds it by name"] = (((p % 20 - patch % 20).abs() < 2) & ((p // 20 - patch // 20).abs() < 2)).float().mean().item()
    # what would come of it: the ways that were really tried at this very moment, but only those it had in mind itself: the teacher steers by what only the teacher knows, and its ways give away how they end
    i, at = b["try_at"].unbind(-1)
    those = (b["try_own"] > 0).float().topk(OWN, -1).indices
    its = lambda x: x.gather(1, those.view(*those.shape, *[1] * (x.ndim - 2)).expand(-1, -1, *x.shape[2:]))
    v, way, events, pads, mine = its(b["try_worth"]), its(b["try_way"]), its(b["try_events"]), its(b["try_pads"]).float() / 100, (its(b["try_own"]) > 0) & (b["some"] > 0)
    around = lambda i, at: (tuple(x[i * T + at] for x in o["around"]), b["given"][i, at])
    known = lived(brain, o, b, i, at, torch.is_grad_enabled())
    with torch.autocast("cuda", torch.bfloat16):
        e = brain.what_if(o["mind"][i, at], brain.deeds(pads, b["means"][i], b["used"][i], hints_at(b, i, at)), *around(i, at), known)
        nearer, happens = brain.what_if.places(o["mind"][i, at], b["try_way"][..., :3], *around(i, at), known)
        first = torch.randint(0, max(1, T - AHEAD), (n, 6), device=dev)  # and the way really gone: what the state of mind was then
        row = torch.arange(n, device=dev)[:, None]
        run, turned = b["press"][row[..., None], first[..., None] + torch.arange(AHEAD, device=dev)], b["yaw"][row, first][..., None] - b["yaw"][row[..., None], first[..., None] + torch.arange(AHEAD, device=dev)]
        run = torch.cat([swing(run[..., :3], turned)[..., :2], run[..., 2:]], -1)
        f = brain.what_if(o["mind"][row, first].flatten(0, 1), brain.deeds(run.flatten(0, 1)[:, None], *(x[:, None].expand(-1, 6, *x.shape[1:]).flatten(0, 1) for x in (b["means"], b["used"])), hints_at(b, row.expand_as(first).flatten(), first.flatten())), *around(row.expand_as(first).flatten(), first.flatten()))
    mean = lambda x: (x.mean((-1, -2)) * mine).sum() / mine.sum().clamp_min(1)
    know, goal = way.isfinite(), torch.nan_to_num(ASINH(way))
    far = ((torch.nan_to_num(way[:, :, -1, :3]).norm(dim=-1) * mine).sum(-1) / mine.sum(-1).clamp_min(1)).clamp_min(0.3)[:, None, None, None]  # how far these ways lead at all: a hand's breadth counts at the stove, not in a race
    off = lambda q: F.smooth_l1_loss(SINH(e[q][..., :3].float()) / far, torch.nan_to_num(way[..., :3]) / far, beta=0.1, reduction="none")
    L["what if: way"] = mean(off("way")) + 0.3 * mean(off("first")) + mean(F.smooth_l1_loss(e["way"][..., 3:].float(), goal[..., 3:], beta=0.1, reduction="none") * know[..., 3:])
    L["what if: events"] = 0.6 * len(EVENTS) * mean(F.binary_cross_entropy_with_logits(e["events"].float(), events.clamp(0, 1).ceil(), reduction="none"))
    rank, many = lambda x: x.masked_fill(~mine, -1e4), mine.sum(-1)
    L["lie of the land"] = 0.5 * ((F.smooth_l1_loss(nearer.float(), ASINH(b["try_way"][..., 3]), beta=0.2, reduction="none") + 0.6 * F.binary_cross_entropy_with_logits(happens.float(), b["try_events"].clamp(0, 1).ceil(), reduction="none").sum(-1)).mean((-1, -2)) * b["some"]).mean()
    stake = ((rank(v).amax(-1) - (v * mine).sum(-1) / many.clamp_min(1)).clamp(0.25, 4) * (many > 1)).float()  # where nothing much depends on what one does there is not much to be learned
    L["what if: worth"] = WORTH * -(rank(v / 0.5).softmax(-1) * rank(e["worth"].float()).log_softmax(-1) * mine).sum(-1).mul(stake).sum() / stake.sum().clamp_min(1)
    then = first[..., None] + SEG * (1 + torch.arange(AHEAD // SEG, device=dev))
    ok = b["there"][row[..., None], then.clamp_max(T - 1)] * (then < T) * b["there"][row, first][..., None] * live[row, first][..., None]
    free = lambda x: F.normalize(x.float(), dim=-1)
    target = free(o["mind"][row[..., None], then.clamp_max(T - 1), : brain.free].float().mean(-2).detach())
    L["what if: mind"] = 0.1 * ((1 - (free(f["later"][:, 0].unflatten(0, (n, 6))) * target).sum(-1)) * ok).sum() / ok.sum().clamp_min(1)
    with torch.no_grad():
        q = w > 0
        (x, y), (tx, ty) = stick_of(o["stick"].float().softmax(-1)), stick_of(steer)
        goes, should, was = torch.hypot(x, y) > 0.3, torch.hypot(tx, ty) > 0.3, b["press"]
        between = lambda x, y: torch.atan2(x * ty - y * tx, x * tx + y * ty).abs() * 180 / math.pi
        off, new = between(x, y), should & q & (torch.hypot(was[..., 0], was[..., 1]) > 0.3) & (between(was[..., 0], was[..., 1]) > 30)  # and where it has to turn away from what is pressed now: there one sees whether it looks, or only goes on
        if (goes & should & q).any():
            N["way off, degrees"] = off[goes & should & q].median().item()
        if new.any():
            N["turns it finds"] = ((off < 30) & goes & new).sum().item() / new.sum().item()
            N["turns one finds who only runs on"] = ((between(torch.zeros_like(tx), torch.ones_like(ty)) < 30) & new).sum().item() / new.sum().item()
            told = (b["given"][..., 1, :] != b["given"][..., 3, :]).any(-1)
            for k, m_ in (("when shown the next step", told), ("when told nothing", ~told)):
                if (new & m_).any():
                    N[f"turns it finds {k}"] = ((off < 30) & goes & new & m_).sum().item() / (new & m_).sum().item()
        N["goes instead of standing, stands instead of going"] = ((goes != should) & q).sum().item() / max(1, q.sum().item())
        N["stick: beyond what cannot be known"] = ((stick + torch.xlogy(steer, steer).sum(-1)) * w).sum().item() / W.item()
        p, a = (o["button"] > 0) & (use > 0) & q[..., None], (press > 0.5) & (use > 0) & q[..., None]
        N["presses right"], N["presses found"] = ((p & a).sum() / p.sum().clamp_min(1)).item(), ((p & a).sum() / a.sum().clamp_min(1)).item()
        right = hit.gather(-1, point[..., :-1].argmax(-1, keepdim=True))[..., 0]
        N["knows whether it is anywhere"] = (((point[..., -1] < 0) == (some > 0)).all(-1) * m).sum().item() / max(1, m.sum().item())
        for j, key in enumerate(("goal", "next step")):
            g = (m > 0) & (some[..., j] > 0)
            N[f"{key} picked"] = (right[..., j] & g).sum().item() / max(1, g.sum().item())
            N[f"{key} in sight or in mind"] = g.sum().item() / max(1, (m > 0).sum().item())
        best = rank(v).amax(-1)
        middle = (v * mine).sum(-1) / many.clamp_min(1)
        wide = (many > 3) & (best - middle > 0.3)
        won = lambda says: ((v.gather(-1, rank(says).argmax(-1, keepdim=True))[:, 0] - middle) / (best - middle))[wide].mean().item()  # of what the best of its own ways would have brought: how much does it get by its own forecast?
        if wide.any() and len(v) > 8 and (random.random() < 0.1 or not torch.is_grad_enabled()):  # and in the state of mind of some other moment: what is good everywhere is no foresight
            with torch.autocast("cuda", torch.bfloat16):
                other = brain.what_if(o["mind"][i, at].roll(1, 0), brain.deeds(pads, b["means"][i], b["used"][i], hints_at(b, i, at)), *around(i.roll(1, 0), at.roll(1, 0)), tuple(x.roll(1, 0) for x in known))["worth"].float()
            N["own ideas: share of the best found"] = won(e["worth"].float())
            N["own ideas: gained by seeing this very moment"] = N["own ideas: share of the best found"] - won(other)
        N["what if: metres off after 2.4 s, in body heights"] = (SINH(e["way"][:, :, -1, :3].float()) - way[:, :, -1, :3]).norm(dim=-1)[mine].median().item() if mine.any() else 0.0
        if (seen := know[..., 4] & mine[..., None]).any():
            N["what if: how well it will see where to next, off by"], N["what if: and if it always said the same"] = (SINH(e["way"][..., 4].float()) - way[..., 4]).abs()[seen].mean().item(), (way[..., 4][seen] - way[..., 4][seen].median()).abs().mean().item()
        if mine.any():
            N["what if: off, as a part of the way"] = ((SINH(e["way"][:, :, -1, :3].float()) - way[:, :, -1, :3]).norm(dim=-1) / far[:, :, 0, 0])[mine].median().item()
            if (turns := know[..., 5] & mine[..., None]).any():
                N["what if: how the view will have turned, off by, degrees"], N["what if: and how far it turned"] = ((SINH(e["way"][:, :, -1, 5].float()) - way[:, :, -1, 5]).abs()[turns[:, :, -1]].median() * 57.3).item(), (way[:, :, -1, 5].abs()[turns[:, :, -1]].median() * 57.3).item()
        N["what if: metres made in 2.4 s"] = way[:, :, -1, :3].norm(dim=-1)[mine].median().item() if mine.any() else 0.0
        for k, name in ((2, "deadly"), (1, "painful"), (0, "gainful")):  # and does it know which of them end so?
            p, so = e["events"][..., k].float().amax(-1), events[..., k].amax(-1) > 0
            if split := [j for j in range(len(v)) if (so[j] & mine[j]).any() and (~so[j] & mine[j]).any()]:
                N[f"own ideas: tells the {name} ones (0.5: no idea)"] = float(np.mean([(p[j][so[j] & mine[j]][:, None] > p[j][~so[j] & mine[j]][None]).float().mean().item() for j in split]))
    return L, N, ((stick * w).sum(1) / w.sum(1).clamp_min(1)).tolist()


class Muon(torch.optim.Optimizer):
    """Every direction of a weight matrix moves alike: the step is the momentum made orthogonal (Jordan 2024), as large as Adam's would be (Liu 2025), so that the same rate serves both. For the matrices inside the layers; everything else stays with Adam."""

    def __init__(self, params, lr, momentum=0.95, weight_decay=0.02):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            alike = defaultdict(list)
            for p in g["params"]:
                if p.grad is not None:
                    alike[p.shape].append(p)
            for shape, P in alike.items():  # all of one size at once
                G = torch.stack([p.grad for p in P])
                for p in P:
                    if "m" not in self.state[p]:
                        self.state[p]["m"] = torch.zeros_like(p)
                M = [self.state[p]["m"] for p in P]
                torch._foreach_mul_(M, g["momentum"]), torch._foreach_add_(M, list(G.unbind()))
                x = G + g["momentum"] * torch.stack(M)
                if tall := shape[0] > shape[1]:
                    x = x.transpose(1, 2)
                x = x / x.flatten(1).norm(dim=1).clamp_min(1e-12)[:, None, None]
                for _ in range(5):
                    y = x @ x.transpose(1, 2)
                    x = 3.4445 * x + (-4.7750 * y + 2.0315 * y @ y) @ x
                x = (x.transpose(1, 2) if tall else x) * 0.2 * max(shape) ** 0.5
                torch._foreach_mul_(P, 1 - g["lr"] * g["weight_decay"]), torch._foreach_add_(P, list(x.unbind()), alpha=-g["lr"])


class Both:
    """Two ways of taking steps at once, as if they were one"""

    def __init__(self, *opts):
        self.opts, self.param_groups = opts, [g for o in opts for g in o.param_groups]

    def step(self):
        [o.step() for o in self.opts]

    def zero_grad(self, **q):
        [o.zero_grad(**q) for o in self.opts]

    def state_dict(self):
        return [o.state_dict() for o in self.opts]

    def load_state_dict(self, s):
        [o.load_state_dict(x) for o, x in zip(self.opts, s)]


def steps(brain, rate, muon):
    P = list(brain.named_parameters())
    inner = {k for k, p in P if muon and p.ndim == 2 and min(p.shape) >= 128 and any(x in k for x in ("near.", "layers.", "ground.", "show."))}  # the matrices inside the layers
    of = lambda ok: [p for k, p in P if k not in inner and ok(p)]
    adam = torch.optim.AdamW([dict(params=of(lambda p: p.ndim > 1), weight_decay=0.02), dict(params=of(lambda p: p.ndim <= 1), weight_decay=0.0)], lr=rate, betas=(0.9, 0.98), fused=True)
    return Both(adam, Muon([p for k, p in P if k in inner], rate)) if inner else adam


def tale(s):
    """Of every moment of a stretch at which ways were tried: what there was to be seen, how the last three seconds went and what came of each way. Small enough to keep all of them"""
    q, out = s["trail"], []
    for j, (at, free, fixed) in enumerate(s["tried"]):
        if at >= s["burn"]:
            c = s["start"] + at - q["first"]
            out.append(dict(game=s["game"], seed=s["seed"], t=int(s["start"] + at), free=int(free), fixed=int(fixed), jpg=cv2.imencode(".jpg", cv2.imdecode(s["jpg"][at], cv2.IMREAD_COLOR), [cv2.IMWRITE_JPEG_QUALITY, 85])[1], tries=[x[j] for x in s["tries"]], **{k: q[k][max(0, c - 30) : c + 1] for k in ("way", "yaw", "pads", "felt")}, **{k: np.asarray(s[k][at]) for k in ("me", "tall", "front", "goal", "next", "want", "given")}))
    return out


# ---- the crowds, each a process
def games_of(a):
    """--games a,b,c or @file: the file is read again and again, so games can be added while the learning goes on."""
    return [g for g in (Path(a.games[1:]).read_text().split() if a.games[0] == "@" else a.games.split(",")) if g]


def fewest(games, runs):
    """The games in the order in which a round begins with them: first those that were practised least in all rounds so far"""
    had = Counter()
    for f in Path(runs).glob("*/lives.jsonl"):
        for line in open(f):
            try:
                d = json.loads(line)
            except ValueError:  # just being written
                continue
            had[d["game"]] += d["ticks"]
    return sorted(games, key=lambda g: had[g])


def loiter(out, file, name=""):
    """What does one wait for? Looks two hundred times a second at which line of this file (of the function called so; else the innermost) the main thread stands on, and writes it down every two minutes"""
    main, H, since = threading.main_thread().ident, Counter(), time.time()
    while True:
        time.sleep(0.005)
        f, seen = sys._current_frames().get(main), None
        while f:
            if not seen and f.f_code.co_filename.endswith(file) and name in ("", f.f_code.co_name):
                seen = f.f_lineno
            f = f.f_back
        H[seen] += 1
        if time.time() - since > 120:
            out.write_text(json.dumps([[k, round(v / H.total(), 3)] for k, v in H.most_common(14)]))
            H, since = Counter(), time.time()


def crowd(i, q, n, card, args, stop):
    if os.environ.get("YARD_MPS") and str(card) in os.environ.get("YARD_MPS_ON", "0,1,2"):  # several crowds on one card work at the very same time instead of taking turns: NVIDIA's service for that listens in this folder
        os.environ["CUDA_MPS_PIPE_DIRECTORY"] = os.environ["YARD_MPS"]
    torch.set_num_threads(4)
    sys.setswitchinterval(5e-4)  # others read aside in this same program: they must not keep the play waiting
    from yard import player
    from yard.crowd import Crowd

    for x in args.trial.split(",") if args.trial and i % 2 else ():  # every other crowd plays another way: which of them does better is seen while they practise
        name, value = x.split("=")
        setattr(player, name, type(getattr(player, name))(float(value)))
    c = None
    if os.environ.get("YARD_LOITER"):
        threading.Thread(target=loiter, args=(args.out / f"loiter_{i}.json", "crowd.py", "tick"), daemon=True).start()
    try:
        c = Crowd(fewest(games_of(args), args.out.parent), n, f"cuda:{card}", args.eyes, card=card, seed=1000 * i + args.seed, copies=args.copies, share=args.share, hard=(0.0, args.hard), log=str(args.out / f"engine_{i}.log"), room=args.home, first=i * n, fast=True, much=args.much, sights=args.sights)
        mark, now, t0, told, beat, was, reads = args.out / "brain.pt", 0, time.time(), 0, 0, 0, None
        while not stop.is_set():
            if not reads and (m := mark.stat().st_mtime) != now:  # read aside: the play goes on
                now, reads = m, c.movers.submit(torch.load, mark, map_location="cpu", weights_only=False)
            if reads and (reads.done() or not c.beat):
                try:
                    done, reads = reads, None
                    c.load(done.result())
                    past = (time.time() - t0) / (3600 * args.hours)
                    c.share = args.share + (args.share_end - args.share) * min(1, past / 0.6)
                    c.hard = (0.0, min(1.0, args.hard + (1 - args.hard) * past))
                except Exception as e:
                    print("weights not read:", e, flush=True)
            new = c.tick()
            for about, (words, read, means, used) in c.books:
                q.put(dict(book=about, **{"is": (words[read].numpy(), means.numpy(), used.numpy())}))
            c.books.clear()
            for s in new:
                q.put(s)
            if time.time() - told > 30:
                pace = [round(1000 * (time.time() - told) / max(1, c.beat - beat)), round((c.ticks - was) / max(1, c.beat - beat), 1)] if told else [0, 0]
                told, c.games, beat, was = time.time(), games_of(args), c.beat, c.ticks
                q.put(dict(crowd=i, pace=pace, ticks=c.ticks, seconds=told - t0, done=c.done, tally=sum(b.tally for b in c.bodies), broke=sum(b.broke for b in c.bodies), spent=(c.spent / c.spent.sum().clip(1e-6)).round(2).tolist()))
                c.done, c.spent[:] = [], 0
                for b in c.bodies:
                    b.tally = np.zeros_like(b.tally)
    except Exception:
        traceback.print_exc()
        q.put(dict(crowd=i, dead=traceback.format_exc()[-800:]))
    finally:
        if c:
            c.close()


def learner(r, a, stop):
    card, n = a.cards[r], a.batch[r]
    dev, total = torch.device(f"cuda:{card}"), sum(a.batch)
    torch.cuda.set_device(dev)
    torch.set_num_threads(8)
    sys.setswitchinterval(2e-4)  # others make batches ready in this same program: whoever launches the work for the card must not wait for them at every step
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{a.port}", rank=r, world_size=len(a.cards), timeout=timedelta(minutes=10), device_id=dev)
    torch.manual_seed(a.seed)
    eyes, brain, step = Eyes(a.eyes, dev), Brain().to(dev), 0
    eyes.retina.compile()
    brain._now = torch.compile(brain._now, dynamic=True)
    if a.start:
        ck = torch.load(a.start, map_location="cpu", weights_only=False)
        brain.take(ck["brain"])
        step = ck.get("step", 0)
        if "core" in ck:
            eyes.core.load_state_dict(ck["core"])
    slow = {k: v.detach().clone() for k, v in brain.state_dict().items()}  # a running mean of the weights: this is what plays
    P = list(brain.parameters())
    opt = steps(brain, a.rate, a.muon)
    clear, E = {k: v.detach().clone() for k, v in eyes.core.state_dict().items()}, [q for k, q in eyes.core.named_parameters() if a.eyes_rate and not k.startswith(("marks", "it", "fin", "pt", "base", "slot", "none", "old", "name", "keen", "hunch", "gain"))]  # the same of the eyes; what they follow marks with is not used here
    eyes_opt, look = torch.optim.AdamW(E, lr=a.eyes_rate, betas=(0.9, 0.98), weight_decay=0.02, fused=True) if E else None, lambda rgb: torch.cat([eyes.retina(x) for x in rgb.flatten(0, 1).split(192)]).clone().unflatten(0, rgb.shape[:2])

    def together(P):
        """Every card has worked out a part of what is to change: all of it together"""
        flat = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten() for p in P])
        dist.all_reduce(flat)
        for p, g in zip(P, flat.split([p.numel() for p in P])):
            p.grad = g.view_as(p)
        return torch.nn.utils.clip_grad_norm_(P, 1.0)

    warm = 100
    if a.start and (full := Path(a.start).with_name("state.pt")).exists():  # go on as if it had never stopped
        st = torch.load(full, map_location="cpu", weights_only=False)
        if "core" in st:
            eyes.core.load_state_dict(st["core"])
        if not brain.take(st["brain"]) and isinstance(st["opt"], list) == isinstance(opt, Both):  # unless it has parts it did not have then, or goes another way about it
            opt.load_state_dict(st["opt"])
            warm = 30

    def save_all():
        if r == 0:
            torch.save(dict(brain=brain.state_dict(), core=eyes.core.state_dict(), opt=opt.state_dict(), step=step), a.out / "state.new")
            (a.out / "state.new").replace(a.out / "state.pt")

    def save(name="brain.pt"):
        if r == 0:
            tmp = a.out / (name + ".new")
            torch.save(dict(brain={k: v.half() if v.is_floating_point() else v for k, v in slow.items()}, core=clear, cfg=brain.cfg, step=step, games=games_of(a), eyes=a.eyes), tmp)
            tmp.replace(a.out / name)

    save()
    dist.barrier()
    ctx = mp.get_context("spawn")
    q = ctx.Queue(200)
    mine = [i for i, c in enumerate(a.crowds) if c == r]
    jobs = [ctx.Process(target=crowd, args=(i, q, a.each, a.on[i] if a.on else card, a, stop)) for i in mine]
    [j.start() for j in jobs]
    shelf, t0, came, ticks, ends, spent = Shelf(a.room, r), time.time(), 0, {}, [], {}
    if os.environ.get("YARD_LOITER"):
        threading.Thread(target=loiter, args=(a.out / f"loiter_learner_{r}.json", "learn.py"), daemon=True).start()
    tales = open(a.out / f"tales_{r}.pkl", "ab") if a.tales else None
    pool, ready, watch, per, said, sat, one = ThreadPoolExecutor(8), deque(), defaultdict(list), defaultdict(list), time.time(), 0, step
    kept, drawn, tally = time.time(), 0, {}  # tally: how good its own ideas were in every crowd (Body._judge)

    def take(block=False):
        nonlocal came
        try:
            while True:
                s = q.get(timeout=5) if block else q.get_nowait()
                block = False
                if "dead" in s:
                    print(s["dead"], flush=True)
                elif "book" in s:
                    shelf.keep_book(s["book"], s["is"])
                elif "crowd" in s:
                    ticks[s["crowd"]], spent[s["crowd"]] = (s["ticks"], s["seconds"]), [*s["pace"], *s["spent"]]  # milliseconds a beat, bodies that live at it; of its time so much goes into seeing, deciding, waiting
                    tally[s["crowd"]] = tally.get(s["crowd"], 0) + s["tally"]
                    ends.extend(dict(d, at=round(time.time() - t0), crowd=s["crowd"]) for d in s["done"])
                else:
                    shelf.add(s)
                    came += 1
                    if a.tales:
                        tales.write(pickle.dumps(tale(s), 5))
        except (queue.Empty, OSError, EOFError):  # the last two: a crowd that is gone took with it what it had not handed over yet
            pass

    def taking():
        """What comes from the play is put on the shelf aside"""
        while not ended:
            take(True)

    ended = []
    threading.Thread(target=taking, daemon=True).start()

    def agree(x):
        x = torch.tensor([float(x)], device=dev)
        dist.all_reduce(x, dist.ReduceOp.MIN)
        return x.item() > 0

    def one_batch(kept=False):
        while not kept and len(ready) < 4:
            ready.append(pool.submit(shelf.batch, n))
        now = time.time()
        b, names, first = shelf.batch(n, True) if kept else ready.popleft().result()
        watch["seconds waiting for a batch"].append(time.time() - now)
        b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
        return (*losses(brain, *(lambda o, tspot, there: (o, b, tspot, there))(*think(brain, eyes, b))), names, first)

    def sit():
        """The examination: the same questions every time, first told nothing, then told the goal and the next step"""
        out = {}
        for who, S in (("new layouts", [s for s in shelf.kept if s["game"] not in APART]), ("new games", [s for s in shelf.kept if s["game"] in APART])):
            seen, packs = defaultdict(list), deque(S[i : i + n] for i in range(0, len(S) - n + 1, n))
            wait = deque()
            while packs or wait:
                while packs and len(wait) < 4:
                    wait.append(pool.submit(shelf.pack, packs.popleft()))
                b = {k: v.to(dev, non_blocking=True) for k, v in wait.popleft().result()[0].items()}
                for told in (0, 1):
                    b["given"][:, :, :2] = b["told"] * told
                    L, N, _ = losses(brain, *(lambda o, tspot, there: (o, b, tspot, there))(*think(brain, eyes, b)))
                    [seen[f"{who}, {'told' if told else 'alone'}: {k}"].append(float(v)) for k, v in [*L.items(), *N.items()]]
            out |= {k: float(np.mean(v)) for k, v in seen.items()}
        return out

    def eyes_step(share):
        L = {}
        eyes_opt.zero_grad(set_to_none=False)
        try:
            rgb, truth = shelf.looks(a.eyes_batch, dev, pool)
            L = lesson(eyes.core, look(rgb), truth)[0]
            (sum(L.values()) / len(a.cards)).backward()
        except torch.OutOfMemoryError:
            eyes_opt.zero_grad(set_to_none=False)
            torch.cuda.empty_cache()
        eyes_opt.param_groups[0]["lr"] = a.eyes_rate * share
        if torch.isfinite(together(E)):
            eyes_opt.step()
        return L

    try:
        if a.exam:
            shelf.examine(a.exam, r, len(a.cards))
        for old in sorted(Path(a.start).parent.glob("shelf_*.pkl"))[r :: len(a.cards)] if a.start else ():
            shelf.fetch(old)
        drawn = -sum(USES - s.get("uses", 0) for d in shelf.all.values() for s in d)  # what is still to be learned from these
        while not agree(len(shelf) >= 60):  # every card has something to learn from
            time.sleep(0.2)
            if (a.out / "STOP").exists() or not any(j.is_alive() for j in jobs) and a.crowds:
                raise RuntimeError("told to stop, or all crowds of this card are gone")
        while agree(time.time() - t0 < a.hours * 3600 and not (a.out / "STOP").exists()):
            while not agree(drawn + n <= USES * came + 200 or (a.out / "STOP").exists() or time.time() - t0 > a.hours * 3600):  # it has learned all there is to learn just now: more has to be lived through first
                time.sleep(0.05)
            rate = a.rate * min(1, (step - one + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, (time.time() - t0) / (a.hours * 3600)))))
            opt.zero_grad(set_to_none=False)
            try:
                L, N, each, names, first = one_batch()
                (sum(L.values()) * n / total).backward()
                drawn += n
            except torch.OutOfMemoryError:  # somebody else needed the card just now: this step is taken without it
                print("card", card, "was full at step", step, flush=True)
                L, N, each, names, first = {}, {}, [], [], []
                opt.zero_grad(set_to_none=False)
                torch.cuda.empty_cache()
            for g in opt.param_groups:
                g["lr"] = rate
            size = together(P)
            if torch.isfinite(size):
                opt.step()
            step += 1
            brain.moves.ripe += 1
            brain.moves.led += 1
            with torch.no_grad():
                keep = min(0.997, 1 - 1 / (step - one + 2))
                torch._foreach_lerp_([v for v in slow.values() if v.is_floating_point()], [v for v in brain.state_dict().values() if v.is_floating_point()], 1 - keep)
            if E and step % 4 == 0:  # and the eyes, now and then: what was true in some of the same stretches
                see = eyes_step(rate / a.rate)
                [watch["eyes: " + k].append(float(v.detach())) for k, v in see.items()]
                with torch.no_grad():
                    torch._foreach_lerp_(list(clear.values()), list(eyes.core.state_dict().values()), 1 - keep)
            for k, v in [*L.items(), *N.items(), ("size", size)]:
                watch[k].append(float(v.detach()) if torch.is_tensor(v) else v)
            for g, x, new in zip(names, each, first):
                per[g].append(x)
                watch["stick, at first sight" if new else "stick, seen before"].append(x)
            if not agree(time.time() - said < 60):
                said = time.time()
                new = None
                if shelf.exam:
                    if said - sat > a.sit * 60:
                        sat = said
                        with torch.no_grad():
                            new = sit()
                elif len(shelf.kept) >= 8:
                    with torch.no_grad():
                        seen = defaultdict(list)
                        for _ in range(4):
                            L, N, *_ = one_batch(kept=True)
                            [seen[k].append(float(v)) for k, v in [*L.items(), *N.items()]]
                        new = {k: float(np.mean(v)) for k, v in seen.items()}
                got = [None] * len(a.cards)
                dist.all_gather_object(got, dict(watch={k: float(np.mean(v)) for k, v in watch.items()}, new=new, per={k: float(np.mean(v)) for k, v in per.items()}, came=came, shelf=len(shelf), ticks=sum(x[0] for x in ticks.values()), rate=sum(x[0] / x[1] for x in ticks.values()), ends=ends, tally=dict(tally), spent=list(spent.values())))
                if r == 0:
                    mean = lambda D: {k: round(float(np.mean([d[k] for d in D if k in d])), 4) for k in dict.fromkeys(k for d in D for k in d)}
                    done = [d for g in got for d in g["ends"]]
                    row = dict(step=step, minutes=round((said - t0) / 60, 1), rate=rate, stretches=sum(g["came"] for g in got), shelf=sum(g["shelf"] for g in got), ticks=sum(g["ticks"] for g in got), per_second=round(sum(g["rate"] for g in got), 1), **mean([g["watch"] for g in got]), lives=len(done), spent=[x for g in got for x in g["spent"]])
                    row["its plans"] = {c: x.round(2).tolist() for g in got for c, x in sorted(g["tally"].items())}  # crowd: for each kind of idea (Player.thoughts, the first is what it does): share of the best way there is (sum, moments), opens the way where one can (sum, moments)
                    row["never learned from"], row["stick of each game"] = mean([g["new"] for g in got if g["new"]]), mean([g["per"] for g in got])
                    with open(a.out / "lives.jsonl", "a") as f:
                        f.writelines(json.dumps(d) + "\n" for d in done)
                    with open(a.out / "log.jsonl", "a") as f:
                        f.write(json.dumps(row) + "\n")
                    print(json.dumps(row), flush=True)
                watch.clear(), per.clear(), ends.clear()
                tally.clear()
                save()
                if time.time() - kept > 900:  # so that little is lost if this ends badly
                    kept = time.time()
                    save_all()
                    shelf.store(a.out / f"shelf_{r}.new", 6)
                    (a.out / f"shelf_{r}.new").replace(a.out / f"shelf_{r}.pkl")
    finally:
        save()
        save(f"brain_{step:07d}.pt")
        save_all()
        stop.set()
        shelf.store(a.out / f"shelf_{r}.pkl", 20)
        end = time.time() + 40
        while any(j.is_alive() for j in jobs) and time.time() < end:
            time.sleep(0.2)
        ended.append(True)
        [j.terminate() for j in jobs if j.is_alive()]
        q.cancel_join_thread()
        dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ints = lambda x: [int(q) for q in x.split(",") if q]
    p.add_argument("out", type=Path)
    p.add_argument("--games", required=True, help="a,b,c or @file with their names; the file may change while this runs")
    p.add_argument("--home", type=Path, default=HOME, help="the folder the games are in")
    p.add_argument("--eyes", default=EYES)
    p.add_argument("--from", dest="start", default="")
    p.add_argument("--hours", type=float, default=1.0)
    p.add_argument("--cards", type=ints, default=[2, 0, 1], help="one learner on each")
    p.add_argument("--batch", type=ints, default=[8, 6, 6], help="stretches a step on each card")
    p.add_argument("--crowds", type=ints, default=[0, 1, 2], help="for each crowd the learner (0, 1, ..) it feeds; '': none, it only learns from what is on the shelf")
    p.add_argument("--on", type=ints, default=None, help="the card each crowd plays on, if not the learner's")
    p.add_argument("--each", type=int, default=24, help="games in a crowd")
    p.add_argument("--room", type=int, default=3000, help="stretches kept by each learner (about 4 MB each)")
    p.add_argument("--copies", type=int, default=40, help="so many ways the teacher tries whenever it looks ahead, those of the pupil among them")
    p.add_argument("--share", type=float, default=0.85, help="how much the teacher drives, at first")
    p.add_argument("--share-end", type=float, default=0.35)
    p.add_argument("--hard", type=float, default=0.4)
    p.add_argument("--much", type=float, default=1.0, help="how much of what must not matter differs from life to life (yard/guise.py)")
    p.add_argument("--rate", type=float, default=3e-4)
    p.add_argument("--muon", action="store_true", help="another way of taking steps for the matrices inside the layers (Muon)")
    p.add_argument("--exam", default="", help="a set of stretches nobody learns from (yard/examset.py): the same questions all along")
    p.add_argument("--sit", type=float, default=25, help="minutes from one examination to the next")
    p.add_argument("--tales", action="store_true", help="keep of every moment at which ways were tried the picture, the last three seconds and what came of each way (some 27 KB each)")
    p.add_argument("--sights", default="", help="a folder in which to write down what is seen, for the mind at home (yard/home.py)")
    p.add_argument("--eyes-rate", type=float, default=1e-4, help="how fast the eyes go on learning; 0: not at all")
    p.add_argument("--eyes-batch", type=int, default=2, help="stretches the eyes learn from at every step")
    p.add_argument("--seed", type=int, default=int(time.time()) % 1000000, help="another one for every run: else each run begins with the same layouts")
    p.add_argument("--port", type=int, default=29531)
    p.add_argument("--trial", default="", help="WAVES=2,..: numbers of yard/player.py that are different for every other crowd")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    ctx = mp.get_context("spawn")
    stop = ctx.Event()
    jobs = [ctx.Process(target=learner, args=(r, a, stop)) for r in range(len(a.cards))]
    [j.start() for j in jobs]
    while any(j.is_alive() for j in jobs):
        if any(j.exitcode not in (None, 0) for j in jobs):  # one is gone: the others cannot go on
            stop.set()
            time.sleep(45)
            [j.terminate() for j in jobs if j.is_alive()]
        time.sleep(1)
    raise SystemExit(max(abs(j.exitcode or 0) for j in jobs))
