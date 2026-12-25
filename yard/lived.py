"""A body learns in a game by its own play there, with nobody to show or to judge anything. What it pressed and where that led teach two things: what comes of what one presses here (Brain.what_if, the way), and how one comes to a place (Brain.moves). Where it led the body feels itself.
What the mind makes of the pictures stays as it is: it is worked out once, and a step of learning takes a tenth of a second. Beside it goes what was tried in practice, three stretches to one, and a pull keeps the weights near the old ones: so nothing is forgotten.
python -m yard.lived brain.pt out.pt --own own.pkl --practice shelf_0.pkl --card 1        own.pkl: from yard/alone.py, or from yard/steer.py --keep 1"""
import argparse
import copy
import math
import pickle
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from yard.learn import Eyes, Shelf, laid, obey, think, whole
from yard.player import EVENTS, MOVE, Brain
from yard.sight import ASINH, swing
from yard.stage import AHEAD, SEG

KEEP = "there", "live", "way", "yaw", "press", "means", "used", "tall", "me", "front", "true", "next", "want", "sure", "some", "try_at", "try_free", "try_pads", "try_way", "try_events", "try_worth"


@torch.no_grad()
def thought(brain, eyes, shelf, S, dev, n=4):
    """What the mind makes of these stretches, n at a time, as if nobody had said where to go, with all that is learned from here"""
    out = []
    for i in range(0, len(S), n):
        b = {k: v.to(dev) for k, v in shelf.pack(S[i : i + n])[0].items()}
        b["given"][:, :, :2] = 0  # else the hands would find there what they are to learn from the places
        o = think(brain, eyes, b)[0]
        out.append(dict({k: b[k].cpu() for k in KEEP}, mind=o["mind"].half().cpu(), felt=o["felt"].float().sigmoid().cpu(), dark=(b["rgb"][:, 1:, ::4, ::4].float().flatten(2).std(-1) < 6).float().cpu()))
    return out


def went(b, each, far):
    """Some moments of every stretch and where the body felt itself to be in each of the `far` ticks after them: from its feet, as it looked then, in body heights. -> which stretch, which ticks (R,far+1), the way (R,far+1,3), whether it can be gone by: not where it went dark or the body feels it died, for then it is somewhere else"""
    (n, T), dev = b["there"].shape, b["there"].device
    i, t = torch.arange(n, device=dev).repeat_interleave(each), torch.randint(T - far, (n * each,), device=dev)
    at = t[:, None] + torch.arange(far + 1, device=dev)
    here = lambda k: b[k][i[:, None], at]
    return i, at, swing(here("way") - b["way"][i, t][:, None], b["yaw"][i, t][:, None]), b["live"][i, t] * b["there"][i, at[:, -1]] * (1 - here("dark").amax(1)) * (1 - here("felt")[..., 2].amax(1))


def comes(brain, b, each=32):
    """Foresight: what was pressed led to where the body felt it came. A wall it ran against teaches as much as an open way"""
    i, at, way, sound = went(b, each, AHEAD)
    with torch.autocast("cuda", torch.bfloat16):
        e = brain.what_if(b["mind"][i, at[:, 0]], brain.deeds(b["press"][i[:, None], at[:, :-1]][:, None], b["means"][i], b["used"][i]))
    off = F.smooth_l1_loss(e["way"][:, 0, :, :3].float(), ASINH(way[:, SEG::SEG]), beta=0.2, reduction="none").mean((1, 2))
    return (off * sound).sum() / sound.sum().clamp_min(1)


def came(brain, b):
    """And what came of the ways that were tried in practice, as in yard/learn.py"""
    i, at = b["try_at"].unbind(-1)
    with torch.autocast("cuda", torch.bfloat16):
        e = brain.what_if(b["mind"][i, at], brain.deeds(b["try_pads"].float() / 100, b["means"][i], b["used"][i]))
    way, events = F.smooth_l1_loss(e["way"].float(), ASINH(b["try_way"]), beta=0.2), F.binary_cross_entropy_with_logits(e["events"].float(), b["try_events"].clamp(0, 1).ceil())
    return b["some"] * (way + 0.6 * len(EVENTS) * events - 0.2 * ((b["try_worth"] / 0.5).softmax(-1) * e["worth"].float().log_softmax(-1)).sum(-1).mean())


def goes(brain, b, each=16, places=3):
    """Hands: to come from here to where one came a while later, press what was pressed. The straighter it went there the more that counts: who pushed against a wall, was not let go or ran about has shown nothing"""
    i, at, way, sound = went(b, each, MOVE * SEG + 1)  # what is decided at a picture is pressed from the next one on
    r, dev = lambda *s: torch.rand(*s, device=way.device), way.device
    k = torch.randint(2, MOVE + 1, (len(i), places), device=dev)  # so many stretches later
    gone, to = F.pad((way[:, 1:] - way[:, :-1]).norm(dim=-1).cumsum(1), (1, 0)), way.gather(1, (1 + k * SEG)[..., None].expand(-1, -1, 3))
    w = (to.norm(dim=-1) / (gone.gather(1, 1 + k * SEG) + 1)) ** 2 * sound[:, None]
    a, far = torch.randn(k.shape, device=dev) * 0.05, (1 + 2 * r(*k.shape) * (r(*k.shape) < 0.5)) * torch.exp(torch.randn(k.shape, device=dev) * 0.1)  # there, or farther on the same way; and nobody points exactly
    shown = torch.stack([to[..., 0] * a.cos() - to[..., 1] * a.sin(), to[..., 0] * a.sin() + to[..., 1] * a.cos(), to[..., 2]], -1) * far[..., None]
    ways, means, used = b["press"][i[:, None], at[:, 1:-1]][:, None].expand(-1, places, -1, -1), b["means"][i], b["used"][i]
    with torch.autocast("cuda", torch.bfloat16):
        q = brain.moves(b["mind"][i, at[:, 0]], brain.deeds(ways[:, :, :-SEG], means, used), brain.places(shown))
    until = (torch.arange(MOVE, device=dev) < k[..., None]).float()  # what came after it was there does not count
    stick, _, press = ((e * until).sum(-1) / until.sum(-1) for e in laid(q, ways, used))
    return 0.4 * ((stick + press) * w).sum() / w.sum().clamp_min(1)


def shown(brain, b):
    """And what the hands learn from the ways tried in practice"""
    L, N = {}, {}
    whole(brain, b, b, L, N), obey(brain, b, b, L, N)
    return sum(L.values())


LESSONS = dict(what_if=(comes, came), moves=(goes, shown))


def teach(brain, part, own, practice, steps, rate, pull, dev, much=1.0, watch=lambda step: None):
    """-> the weights of this part of the brain after so many steps, in each three parts practice and one of what was lived"""
    net, (mine, theirs), seen = getattr(brain, part), LESSONS[part], defaultdict(list)
    old, P = copy.deepcopy(net.state_dict()), list(net.parameters())
    [q.requires_grad_(False) for q in brain.parameters()], [q.requires_grad_(True) for q in P]
    was, opt = [q.detach().clone() for q in P], torch.optim.AdamW(P, lr=rate, betas=(0.9, 0.98), weight_decay=0.0, fused=True)
    some = lambda B: {k: v.to(dev, non_blocking=True) for k, v in random.choice(B).items()}
    for step in range(steps):
        opt.param_groups[0]["lr"] = rate * min(1, (step + 1) / 30) * (0.1 + 0.45 * (1 + math.cos(math.pi * step / steps)))
        for name, lesson, B, share in (*[("practice", theirs, practice, 1 / 3)] * 3, *[("lived", mine, own, much)] * (much > 0)):
            loss = lesson(brain, some(B))
            (loss * share).backward()
            seen[name].append(loss.item())
        torch.nn.utils.clip_grad_norm_(P, 1.0)
        opt.step(), opt.zero_grad()
        with torch.no_grad():
            torch._foreach_lerp_(P, was, pull)
        if step % 100 == 99:
            print(step + 1, {k: round(float(np.mean(v)), 4) for k, v in seen.items()}, watch(step + 1) or "", flush=True), seen.clear()
    new = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(old)
    return new


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("brain"), p.add_argument("out", type=Path)
    p.add_argument("--own", required=True)
    p.add_argument("--practice", required=True)
    p.add_argument("--parts", default="what_if", help="what_if, moves, or both: what_if,moves")
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--rate", type=float, default=1e-4)
    p.add_argument("--pull", type=float, default=1e-3, help="toward the old weights, at every step")
    p.add_argument("--card", type=int, default=1)
    a = p.parse_args()
    dev = torch.device(f"cuda:{a.card}")
    torch.cuda.set_device(dev), torch.set_num_threads(2), torch.manual_seed(0), random.seed(0), np.random.seed(0)
    ck = torch.load(a.brain, map_location="cpu", weights_only=False)
    brain, eyes, shelf, B = Brain(**ck["cfg"]).to(dev), Eyes(ck["eyes"], dev), Shelf(1), {}
    brain.take(ck["brain"]), eyes.core.load_state_dict(ck["core"])
    for k, f, most in (("own", a.own, 10**6), ("practice", a.practice, 500)):
        with open(f, "rb") as f:
            old = pickle.load(f)
        shelf.books, S = old["books"], old["stretches"]
        B[k] = thought(brain, eyes, shelf, random.sample(S, min(most, len(S))), dev)
        del old, S
    for part in a.parts.split(","):
        new = teach(brain, part, B["own"], B["practice"], a.steps, a.rate, a.pull, dev)
        ck["brain"].update({f"{part}.{k}": v.half() if v.is_floating_point() else v for k, v in new.items()})
    torch.save(ck, a.out)


if __name__ == "__main__":
    main()
