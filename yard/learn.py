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
import time
import traceback
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from yard.crowd import BURN, SPAN, TRIES
from yard.player import EVENTS, FEAT, LONG, NB, SIGNS, STICK, TURNS, WORDS, Brain, stick_of
from yard.sight import ASINH, SINH, Core, Retina, ray_of, swing
from yard.stage import AHEAD, HOME, SEG

EYES = "/home/yezus/agent/runs/lab/worlds/20261222/night/eyes/eyes_026050k.pt"
FIELDS = ("body", "way", "yaw", "tilt", "scale", "feet", "last", "press", "aim", "sure", "goal", "next", "want", "looking", "size", "me", "tall", "teach", "fore", "true", "given", "felt", "fore_known")


class Eyes:
    """The pretrained eyes, here only looking."""

    def __init__(self, path, dev):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.core = Core(**ck["cfg"])
        self.core.load_state_dict(ck["core"])
        self.core.to(dev).eval().requires_grad_(False)
        self.retina = Retina(ck["retina"], dev, ck["keep"])
        self.retina.turns = [tuple(a.to(dev) for a in q) for q in ck["turns"]]

    @torch.inference_mode()
    def __call__(self, rgb, first, tilt, scale, feet, piece=384):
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
class Shelf:
    """The last so many stretches of every game: a new game never pushes an old one out, and every game counts the same."""

    def __init__(self, room, seed=0):
        self.room, self.all, self.kept = room, {}, deque(maxlen=160)
        self.r, self.books = random.Random(seed), {}

    def add(self, s):
        if s["seed"] % 24 == 0:  # some lives are never learned from, to see whether it holds
            self.kept.append(s)
        else:
            if s["game"] not in self.all:  # one game more: the others move together a little, none has to go
                self.all[s["game"]] = []
                self.all = {g: deque(d, maxlen=max(20, self.room // len(self.all))) for g, d in self.all.items()}
            self.all[s["game"]].append(s)

    def __len__(self):
        return sum(map(len, self.all.values()))

    def store(self, path, each=100):
        """Some of every game, so that whoever goes on from here has them all in mind from the first moment."""
        some = [s for d in self.all.values() for s in list(d)[:: max(1, len(d) // each)]]
        with open(path, "wb") as f:
            pickle.dump(dict(stretches=some, books={s["about"]: self.books[s["about"]] for s in some}), f, protocol=5)

    def fetch(self, path):
        with open(path, "rb") as f:
            old = pickle.load(f)
        if isinstance(old, dict):
            self.books.update(old["books"])
            [self.add(s) for s in old["stretches"]]

    def keep_book(self, about, book):
        """Every life has its own booklet; those of lives long forgotten go."""
        self.books[about] = book
        if len(self.books) > 1500:
            used = {s["about"] for d in [*self.all.values(), self.kept] for s in list(d)} | set(list(self.books)[-300:])
            self.books = {k: v for k, v in self.books.items() if k in used}

    def batch(self, n, kept=False):
        S = self.all
        if kept:
            S = defaultdict(list)
            for s in list(self.kept):
                S[s["game"]].append(s)
        games = list(S)
        q = [S[self.r.choice(games)] for _ in range(n)]
        return self.pack([d[self.r.randrange(len(d))] for d in q])

    def pack(self, pick, T=SPAN):
        n, M = len(pick), max(8, max(len(s["feat"]) for s in pick))
        rgb = np.zeros((n, T + 1, 240, 320, 3), np.uint8)
        o = dict(there=np.zeros((n, T), np.float32), live=np.zeros((n, T), np.float32), first=np.array([s["first"] for s in pick]), start=np.array([s["start"] for s in pick]), feat=np.zeros((n, M, FEAT), np.int8), spot=np.zeros((n, M, 3), np.float32), tspot=np.zeros((n, M, 3), np.float32), when=np.zeros((n, M), np.int64), map=np.full((n, T, pick[0]["map"].shape[1]), -1, np.int64))
        for k in FIELDS:
            o[k] = np.zeros((n, T, *pick[0][k].shape[1:]), np.float32)
        tries = []
        for i, s in enumerate(pick):
            t, m = len(s["jpg"]), len(s["feat"])
            for j, b in enumerate([s["before"], *s["jpg"]]):
                rgb[i, j] = cv2.imdecode(b, cv2.IMREAD_COLOR)[:, :, ::-1]
            o["there"][i, :t], o["live"][i, s["burn"] : t] = 1, 1
            for k in ("feat", "spot", "tspot", "when"):
                o[k][i, :m] = s[k]
            for k in ("map", *FIELDS):
                o[k][i, :t] = s[k]
            for j, at in enumerate(s["tried"]):
                if at >= s["burn"]:
                    tries.append((i, at, *(q[j] for q in s["tries"])))
        self.r.shuffle(tries)
        o["some"] = np.float32(bool(tries))
        tries = [x if len(x) == 7 else (*x, np.zeros(TRIES, bool)) for x in tries[: 16 * n]] or [(0, 0, np.zeros((TRIES, AHEAD, 18), np.int8), np.zeros((TRIES, AHEAD // SEG, 4)), np.zeros((TRIES, AHEAD // SEG, 4)), np.zeros(TRIES), np.zeros(TRIES, bool))]
        o.update(try_at=np.array([x[:2] for x in tries]), try_pads=np.stack([x[2] for x in tries]), **{k: np.stack([x[j] for x in tries]).astype(np.float32) for j, k in ((3, "try_way"), (4, "try_events"), (5, "try_worth"), (6, "try_own"))})
        U, G = max(1, max(len(s["sign"]) for s in pick)), max(len(s["sign_line"]) for s in pick)
        o.update(sight=np.full((n, T, 2), -1, np.int64), sign=np.zeros((n, U, WORDS), np.float16), sign_line=np.full((n, G, SIGNS), -1, np.int64), sign_at=np.zeros((n, G, SIGNS, 4), np.float32), page=np.full((n, T), -1, np.int64))
        o.update(words=np.zeros((n, LONG, WORDS), np.float32), read=np.zeros((n, LONG), bool), means=np.zeros((n, NB, WORDS), np.float32), used=np.zeros((n, NB), np.float32))
        for i, s in enumerate(pick):
            o["sight"][i, : len(s["sight"])], o["sign"][i, : len(s["sign"])], o["page"][i, : len(s["page"])] = s["sight"], s["sign"], s["page"]
            o["sign_line"][i, : len(s["sign_line"])], o["sign_at"][i, : len(s["sign_at"])] = s["sign_line"], s["sign_at"]
            words, o["means"][i], o["used"][i] = self.books[s["about"]]
            o["words"][i, : len(words)], o["read"][i, : len(words)] = words, True
        every = {x: v for s in pick for x, v in zip(s["names"], s["called"])}  # all names in this batch, each once
        rank = {x: j for j, x in enumerate(every)}
        calls = [np.stack([np.full(len(at), i), at[:, 0], at[:, 1], [rank[s["names"][j]] for j in at[:, 2]]], 1) for i, s in enumerate(pick) if len(at := np.stack([np.repeat(np.arange(len(s["calls"])), s["calls"].shape[1]), *s["calls"].reshape(-1, 2).T], 1)[s["calls"].reshape(-1, 2)[:, 0] >= 0])]
        calls = np.concatenate(calls) if calls else np.zeros((0, 4), np.int64)
        o["names"], o["calls"] = np.stack(list(every.values())) if every else np.zeros((1, WORDS), np.float16), calls[np.random.permutation(len(calls))[:3000]].astype(np.int64)
        out = {k: torch.from_numpy(np.asarray(v)) for k, v in o.items()}
        out["rgb"] = torch.from_numpy(rgb)
        return {k: v.pin_memory() for k, v in out.items()}, [s["game"] for s in pick]


# ---- what is learned
def think(brain, eyes, b):
    """-> what the brain says at every tick of the batch, and where the places of its map truly are"""
    n, T = b["there"].shape
    z, ctx, place = eyes(b["rgb"], b["first"], b["tilt"], b["scale"], b["feet"])
    t = b["start"][:, None] + torch.arange(T, device=z.device)
    line, there = b["map"].clamp_min(0), b["map"] >= 0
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
        scene, have = brain.scene(z.clone(), ctx.clone(), place.clone(), seen, spot, age, there.flatten(0, 1), said, at, ((word >= 0) & (b["page"] >= 0)[..., None]).flatten(0, 1))
        k = torch.arange(T, device=z.device)
        mask = ((k[:, None] >= k[None]) & (k[:, None] - k[None] < brain.span))[None, None, None] & (b["there"][:, None, None, None] > 0)
        press = b["press"][..., 4:]  # what is pressed while this is thought, and what was before
        down = torch.stack([press, F.pad(press, (0, 0, 1, 0))[:, :-1]], -1)
        out = brain(scene, have, b["body"], b["last"], down, b["given"], b["words"], b["read"], b["means"], b["used"], k, k, mask | torch.eye(T, dtype=torch.bool, device=z.device))
    return out, get(b["tspot"]), there


def losses(brain, o, b, tspot, there):
    """-> the parts of what is to be made small, plain numbers to watch, and how well each life of the batch went"""
    (n, T), dev = b["there"].shape, b["there"].device
    live = b["live"]
    w = b["sure"] * live
    W = w.sum().clamp_min(1)
    (steer, turn, press), L, N = b["aim"].split((STICK, 2 * TURNS, NB), -1), {}, {}
    # hands: do what turned out well
    stick = -(steer * o["stick"].float().log_softmax(-1)).sum(-1)
    L["stick"] = (stick * w).sum() / W
    L["view"] = 0.3 * (-(turn.unflatten(-1, (2, TURNS)) * o["view"].float().log_softmax(-1)).sum((-1, -2)) * w).sum() / W
    use = b["used"][:, None].expand(-1, T, -1)
    L["button"] = ((F.binary_cross_entropy_with_logits(o["button"].float(), press, reduction="none") * use).sum(-1) * w).sum() / W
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
    L["point"] = 0.3 * ((where + F.binary_cross_entropy_with_logits(-point[..., -1], some, reduction="none")).sum(-1) * m).sum() / m.sum().clamp_min(1)
    # names: which name a thing has, and where on the picture a name is to be found
    i, at, patch, name = b["calls"].unbind(-1)
    if len(i) and len(b["names"]) > 1:
        with torch.autocast("cuda", torch.bfloat16):
            says = brain.call(brain.words(b["names"].float()))
        says, keys = F.normalize(says.float(), dim=-1), o["key"][i, at]
        sure = brain.strict.exp()
        which, where = keys.gather(1, patch[:, None, None].expand(-1, 1, keys.shape[-1]))[:, 0] @ says.T * sure, torch.einsum("rpc,rc->rp", keys, says[name]) * sure
        L["names"] = 0.1 * (F.cross_entropy(which, name) + F.cross_entropy(where, patch))
        with torch.no_grad():
            N["names it right"] = (which.argmax(-1) == name).float().mean().item()
            p = where.argmax(-1)
            N["finds it by name"] = (((p % 20 - patch % 20).abs() < 2) & ((p // 20 - patch // 20).abs() < 2)).float().mean().item()
    # what would come of it: the ways that were really tried at this very moment
    i, at = b["try_at"].unbind(-1)
    with torch.autocast("cuda", torch.bfloat16):
        e = brain.what_if(o["mind"][i, at], brain.deeds(b["try_pads"].float() / 100, b["means"][i], b["used"][i]))
        first = torch.randint(0, max(1, T - AHEAD), (n, 6), device=dev)  # and the way really gone: what the state of mind was then
        row = torch.arange(n, device=dev)[:, None]
        run = b["press"][row[..., None], first[..., None] + torch.arange(AHEAD, device=dev)]
        f = brain.what_if(o["mind"][row, first].flatten(0, 1), brain.deeds(run, b["means"], b["used"]).flatten(0, 1)[:, None])
    v, way = b["try_worth"], ASINH(b["try_way"])
    L["what if: way"] = b["some"] * 0.5 * F.smooth_l1_loss(e["way"].float(), way, beta=0.2)
    L["what if: events"] = b["some"] * 0.3 * F.binary_cross_entropy_with_logits(e["events"].float(), b["try_events"].clamp(0, 1).ceil()).mul(len(EVENTS))
    L["what if: worth"] = b["some"] * 0.2 * -((v / 0.5).softmax(-1) * e["worth"].float().log_softmax(-1)).sum(-1).mean()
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
        gap = v.amax(-1) - v.mean(-1)
        wide = gap > 0.5
        N["what if: share of the best way found"] = ((v.gather(-1, e["worth"].float().argmax(-1, keepdim=True))[:, 0] - v.mean(-1)) / gap)[wide].mean().item() if wide.any() else 0.0
        mine, says = b["try_own"] > 0, e["worth"].float()
        a, c = v.masked_fill(~mine, -1e4), says.masked_fill(~mine, -1e4)
        many = mine.sum(-1)
        mean = v.mul(mine).sum(-1) / many.clamp_min(1)
        wide = (many > 3) & (a.amax(-1) - mean > 0.3)  # of the ways it had in mind itself: how much of what the best of them would have brought does it get by its own forecast
        if wide.any():
            N["own ideas: share of the best found"] = ((v.gather(-1, c.argmax(-1, keepdim=True))[:, 0] - mean) / (a.amax(-1) - mean))[wide].mean().item()
        N["what if: metres off after 2.4 s, in body heights"] = (SINH(e["way"][:, :, -1, :3].float()) - b["try_way"][:, :, -1, :3]).norm(dim=-1).median().item()
        N["what if: metres made in 2.4 s"] = b["try_way"][:, :, -1, :3].norm(dim=-1).median().item()
    return L, N, ((stick * w).sum(1) / w.sum(1).clamp_min(1)).tolist()


# ---- the crowds, each a process
def games_of(a):
    """--games a,b,c or @file: the file is read again and again, so games can be added while the learning goes on."""
    return [g for g in (Path(a.games[1:]).read_text().split() if a.games[0] == "@" else a.games.split(",")) if g]


def crowd(i, q, n, card, args, stop):
    torch.set_num_threads(4)
    from yard.crowd import Crowd

    c = None
    try:
        c = Crowd(games_of(args), n, f"cuda:{card}", args.eyes, card=card, seed=1000 * i + args.seed, copies=args.copies, share=args.share, hard=(0.0, args.hard), log=str(args.out / f"engine_{i}.log"), room=args.home, first=i * n, fast=True, much=args.much)
        mark, now, t0, told = args.out / "brain.pt", 0, time.time(), 0
        while not stop.is_set():
            if (m := mark.stat().st_mtime) != now:
                try:
                    c.load(mark)
                    now, past = m, (time.time() - t0) / (3600 * args.hours)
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
                told, c.games = time.time(), games_of(args)
                q.put(dict(crowd=i, ticks=c.ticks, seconds=told - t0, done=c.done, broke=sum(b.broke for b in c.bodies), spent=(c.spent / c.spent.sum().clip(1e-6)).round(2).tolist()))
                c.done, c.spent[:] = [], 0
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
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{a.port}", rank=r, world_size=len(a.cards), timeout=timedelta(minutes=10), device_id=dev)
    torch.manual_seed(a.seed)
    eyes, brain, step = Eyes(a.eyes, dev), Brain().to(dev), 0
    if a.start:
        ck = torch.load(a.start, map_location="cpu", weights_only=False)
        brain.take(ck["brain"])
        step = ck.get("step", 0)
    slow = {k: v.detach().clone() for k, v in brain.state_dict().items()}  # a running mean of the weights: this is what plays
    P = list(brain.parameters())
    opt = torch.optim.AdamW([dict(params=[q for q in P if q.ndim > 1], weight_decay=0.02), dict(params=[q for q in P if q.ndim <= 1], weight_decay=0.0)], lr=a.rate, betas=(0.9, 0.98), fused=True)

    warm = 300
    if a.start and (full := Path(a.start).with_name("state.pt")).exists():  # go on as if it had never stopped
        st = torch.load(full, map_location="cpu", weights_only=False)
        if not brain.take(st["brain"]):  # unless it has parts it did not have then
            opt.load_state_dict(st["opt"])
            warm = 30

    def save_all():
        if r == 0:
            torch.save(dict(brain=brain.state_dict(), opt=opt.state_dict(), step=step), a.out / "state.new")
            (a.out / "state.new").replace(a.out / "state.pt")

    def save(name="brain.pt"):
        if r == 0:
            tmp = a.out / (name + ".new")
            torch.save(dict(brain={k: v.half() if v.is_floating_point() else v for k, v in slow.items()}, cfg=brain.cfg, step=step, games=games_of(a), eyes=a.eyes), tmp)
            tmp.replace(a.out / name)

    save()
    dist.barrier()
    ctx = mp.get_context("spawn")
    q = ctx.Queue(200)
    mine = [i for i, c in enumerate(a.crowds) if c == r]
    jobs = [ctx.Process(target=crowd, args=(i, q, a.each, a.on[i] if a.on else card, a, stop)) for i in mine]
    [j.start() for j in jobs]
    shelf, t0, came, ticks, ends, spent = Shelf(a.room, r), time.time(), 0, {}, [], {}
    pool, ready, watch, per, said, one = ThreadPoolExecutor(4), deque(), defaultdict(list), defaultdict(list), time.time(), step
    kept = step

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
                    ticks[s["crowd"]], spent[s["crowd"]] = (s["ticks"], s["seconds"]), s["spent"]
                    ends.extend(dict(d, at=round(time.time() - t0)) for d in s["done"])
                else:
                    shelf.add(s)
                    came += 1
        except queue.Empty:
            pass

    def agree(x):
        x = torch.tensor([float(x)], device=dev)
        dist.all_reduce(x, dist.ReduceOp.MIN)
        return x.item() > 0

    def one_batch(kept=False):
        while not kept and len(ready) < 3:
            ready.append(pool.submit(shelf.batch, n))
        now = time.time()
        b, names = shelf.batch(n, True) if kept else ready.popleft().result()
        watch["seconds waiting for a batch"].append(time.time() - now)
        b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
        return (*losses(brain, *(lambda o, tspot, there: (o, b, tspot, there))(*think(brain, eyes, b))), names)

    try:
        if a.start and (old := Path(a.start).with_name(f"shelf_{r}.pkl")).exists():
            shelf.fetch(old)
        while not agree(len(shelf) >= 60):  # every card has something to learn from
            take(len(shelf) < 60)
            if (a.out / "STOP").exists() or not any(j.is_alive() for j in jobs):
                raise RuntimeError("told to stop, or all crowds of this card are gone")
        while agree(time.time() - t0 < a.hours * 3600 and not (a.out / "STOP").exists()):
            take()
            rate = a.rate * min(1, (step - one + 1) / warm) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1, (time.time() - t0) / (a.hours * 3600)))))
            opt.zero_grad(set_to_none=False)
            try:
                L, N, each, names = one_batch()
                (sum(L.values()) * n / total).backward()
            except torch.OutOfMemoryError:  # somebody else needed the card just now: this step is taken without it
                print("card", card, "was full at step", step, flush=True)
                L, N, each, names = {}, {}, [], []
                opt.zero_grad(set_to_none=False)
                torch.cuda.empty_cache()
            flat = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten() for p in P])
            dist.all_reduce(flat)
            for p, g in zip(P, flat.split([p.numel() for p in P])):
                p.grad = g.view_as(p)
            for g in opt.param_groups:
                g["lr"] = rate
            size = torch.nn.utils.clip_grad_norm_(P, 1.0)
            if torch.isfinite(size):
                opt.step()
            step += 1
            with torch.no_grad():
                keep = min(0.999, 1 - 1 / (step - one + 2))
                torch._foreach_lerp_([v for v in slow.values() if v.is_floating_point()], [v for v in brain.state_dict().values() if v.is_floating_point()], 1 - keep)
            for k, v in [*L.items(), *N.items(), ("size", size)]:
                watch[k].append(float(v.detach()) if torch.is_tensor(v) else v)
            for g, x in zip(names, each):
                per[g].append(x)
            if not agree(time.time() - said < 60):
                said = time.time()
                new = None
                if len(shelf.kept) >= 8:
                    with torch.no_grad():
                        L, N, _, _ = one_batch(kept=True)
                        new = {k: float(v) for k, v in [*L.items(), *N.items()]}
                got = [None] * len(a.cards)
                dist.all_gather_object(got, dict(watch={k: float(np.mean(v)) for k, v in watch.items()}, new=new, per={k: float(np.mean(v)) for k, v in per.items()}, came=came, shelf=len(shelf), ticks=sum(x[0] for x in ticks.values()), rate=sum(x[0] / x[1] for x in ticks.values()), ends=ends, spent=list(spent.values())))
                if r == 0:
                    mean = lambda D: {k: round(float(np.mean([d[k] for d in D if k in d])), 4) for k in dict.fromkeys(k for d in D for k in d)}
                    done = [d for g in got for d in g["ends"]]
                    row = dict(step=step, minutes=round((said - t0) / 60, 1), rate=rate, stretches=sum(g["came"] for g in got), shelf=sum(g["shelf"] for g in got), ticks=sum(g["ticks"] for g in got), per_second=round(sum(g["rate"] for g in got), 1), **mean([g["watch"] for g in got]), lives=len(done), spent=[x for g in got for x in g["spent"]])
                    row["never learned from"], row["stick of each game"] = mean([g["new"] for g in got if g["new"]]), mean([g["per"] for g in got])
                    with open(a.out / "lives.jsonl", "a") as f:
                        f.writelines(json.dumps(d) + "\n" for d in done)
                    with open(a.out / "log.jsonl", "a") as f:
                        f.write(json.dumps(row) + "\n")
                    print(json.dumps(row), flush=True)
                watch.clear(), per.clear(), ends.clear()
                save()
                if step - kept >= 400:
                    kept = step
                    save_all()
    finally:
        save()
        save(f"brain_{step:07d}.pt")
        save_all()
        stop.set()
        shelf.store(a.out / f"shelf_{r}.pkl")
        end = time.time() + 40
        while any(j.is_alive() for j in jobs) and time.time() < end:
            take()
            time.sleep(0.2)
        [j.terminate() for j in jobs if j.is_alive()]
        q.cancel_join_thread()
        dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ints = lambda x: [int(q) for q in x.split(",")]
    p.add_argument("out", type=Path)
    p.add_argument("--games", required=True, help="a,b,c or @file with their names; the file may change while this runs")
    p.add_argument("--home", type=Path, default=HOME, help="the folder the games are in")
    p.add_argument("--eyes", default=EYES)
    p.add_argument("--from", dest="start", default="")
    p.add_argument("--hours", type=float, default=1.0)
    p.add_argument("--cards", type=ints, default=[2, 0, 1], help="one learner on each")
    p.add_argument("--batch", type=ints, default=[8, 6, 6], help="stretches a step on each card")
    p.add_argument("--crowds", type=ints, default=[0, 1, 2], help="for each crowd the learner (0, 1, ..) it feeds")
    p.add_argument("--on", type=ints, default=None, help="the card each crowd plays on, if not the learner's")
    p.add_argument("--each", type=int, default=24, help="games in a crowd")
    p.add_argument("--room", type=int, default=3000, help="stretches kept by each learner (about 4 MB each)")
    p.add_argument("--copies", type=int, default=24)
    p.add_argument("--share", type=float, default=0.85, help="how much the teacher drives, at first")
    p.add_argument("--share-end", type=float, default=0.35)
    p.add_argument("--hard", type=float, default=0.4)
    p.add_argument("--much", type=float, default=1.0, help="how much of what must not matter differs from life to life (yard/guise.py)")
    p.add_argument("--rate", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=int(time.time()) % 1000000, help="another one for every run: else each run begins with the same layouts")
    p.add_argument("--port", type=int, default=29531)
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
