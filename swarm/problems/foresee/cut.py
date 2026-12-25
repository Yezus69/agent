"""Turn recorded play into moments: for every moment at which 16 ways were really tried out, what the player had to go by and what came of each way.
python cut.py CARD OUT.pt FILE...   (shelf_0.pkl of practice rounds 31 to 34, or exam_*.pkl: since round 31 a way is a direction over the ground; before that it was a row of thumb positions, and those recordings must not be mixed in)
The features of what is seen come from the last round's eyes, one and the same for all files.
With OUT ending in _old.pt only the exam games are cut, and what is written is what the brain of the last practice round itself foresees there.
With OUT ending in _look.pt the same moments are cut, and what is written is what lies around as the pretrained picture net alone describes it, and the booklet's words for the
buttons as the pretrained text net gives them: nothing in there has ever learned from a game."""
import os
import random
import sys
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor

LAST = "/home/yezus/agent/runs/lab/worlds/20261223/learn/real34"
sys.path.insert(0, LAST + "_code")
import torch
from yard.learn import *
from yard.player import FEAT, nearby, recall, spread, squeeze
from yard.sight import SINH

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prepare import EXAMS, stamp

card, out, files, n = int(sys.argv[1]), sys.argv[2], sys.argv[3:], 10
OLD, LOOK = out.endswith("_old.pt"), out.endswith("_look.pt")
dev = torch.device(f"cuda:{card}")
torch.cuda.set_device(dev), torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = True
eyes = Eyes(EYES, dev)
eyes.retina.compile()
ck = torch.load(LAST + "/brain_end.pt", map_location="cpu", weights_only=False)
brain = Brain().to(dev)
brain.take(ck["brain"]), eyes.core.load_state_dict(ck["core"]), brain.eval()
hands = ThreadPoolExecutor(6)


def lots():
    for f in files:
        for part in stored(f):
            shelf, some = Shelf(10), [s for s in part["stretches"] if s.get("onward") and s.get("overland") and len(s["tries"][0]) and (not OLD or s["game"] in sum(EXAMS.values(), []))]
            shelf.exam = True
            shelf.books.update(part["books"])
            random.Random(0).shuffle(some)
            for i in range(0, len(some), n):
                some_ = some[i : i + n]
                yield os.path.basename(os.path.dirname(f)) + "/" + os.path.basename(f), some_, shelf, len(some_)


def packed():
    soon, it = deque(), lots()
    while True:
        while len(soon) < 4 and (q := next(it, None)):
            soon.append((q[0], q[1], q[3], hands.submit(q[2].pack, (q[1] * n)[:n])))  # a short last lot is filled up; the double ones are dropped below
        if not soon:
            return
        f, q, many, got = soon.popleft()
        yield f, q, many, got.result()[0]


C, games, seeds, whence, keys, pics, abouts = defaultdict(list), [], [], [], [], [], []
torch.manual_seed(1), random.seed(1)
with torch.no_grad():
    for num, (f, q, many, b) in enumerate(packed()):
        b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
        if b["some"] == 0:
            continue
        o, _, _ = think(brain, eyes, b)
        T, keep = b["there"].shape[1], b["try_at"][:, 0] < many
        i, at = b["try_at"][keep].unbind(-1)
        own = b["try_own"][keep] > 0
        those = own.float().topk(OWN, -1).indices
        its = lambda x: x[keep].gather(1, those.view(*those.shape, *[1] * (x.ndim - 2)).expand(-1, -1, *x.shape[2:]))
        if LOOK:
            now, there, line = torch.arange(len(at), device=dev), o["around"][2][i * T + at], b["map"][i, at].clamp_min(0)
            near = spread(o["around"][1][i * T + at], there)  # the same choice as nearby() makes
            what = torch.cat([squeeze(looked(eyes, b)[0][i * T + at]), b["feat"][i].gather(1, line[..., None].expand(-1, -1, FEAT))], 1)
            d = dict(pads=its(b["try_pads"]).cpu(), way=its(b["try_way"]).float().cpu())
            keys += [stamp(d, k) for k in now.tolist()]
            pics += [bytes(q[int(x)]["jpg"][int(a)]) for x, a in zip(i, at)]  # the picture of the moment and the booklet this player had, for ../choose/reading.py
            abouts += [q[int(x)]["about"] for x in i]
            for k, v in dict(look=what.gather(1, near[..., None].expand(-1, -1, FEAT)), look_ok=there.gather(1, near), look_at=o["around"][1][i * T + at].gather(1, near[..., None].expand(-1, -1, 3)).float(),
                             cell=torch.where(near < what.shape[1] - line.shape[1], near, -1).short(), means=b["means"][i].half(), hint=hints_at(b, i, at).half()).items():
                C[k].append(v.cpu())
            games += [q[int(x)]["game"] for x in i]
            continue
        if OLD:
            known = lived(brain, o, b, i, at, False)
            with torch.autocast("cuda", torch.bfloat16):
                e = brain.what_if(o["mind"][i, at], brain.deeds(its(b["try_pads"]).float() / 100, b["means"][i], b["used"][i], hints_at(b, i, at)), tuple(x[i * T + at] for x in o["around"]), b["given"][i, at], known)
            for k, v in dict(pads=its(b["try_pads"]), way=its(b["try_way"]).float(), old_way=SINH(e["way"][..., :3].float()), old_worth=e["worth"].float()).items():
                C[k].append(v.cpu())
            games += [q[int(x)]["game"] for x in i]
            continue
        seen, seen_at, seen_ok = nearby(tuple(x[i * T + at] for x in o["around"][:3]))
        # its own earlier ways, and the trail
        tick, state = torch.arange(T, device=dev), o["mind"][:, :, : brain.free].float().mean(2)
        now, first = b["start"][i] + at, b["trail_first"].clamp_min(0)[i]
        kept, when = b["trail_state"].float(), b["start"][:, None] + tick
        c, row = (when - b["trail_base"][:, None]) // GRAIN, torch.arange(len(b["start"]), device=dev)[:, None].expand(-1, T)
        ok = (when % GRAIN == 0) & (b["there"] > 0)
        kept[row[ok], c[ok]] = state[ok]
        trail = dict(way=b["trail_way"], yaw=b["trail_yaw"], pads=b["trail_pads"], felt=b["trail_felt"], state=kept)
        base, H = b["trail_base"][i], b["trail_way"].shape[1]
        look = looker(trail, lambda s: (s - base[:, None]).clamp(0, H - 1), i)
        pads, place, turn, came, age, _, have, alike = tried(look, first, now)
        # an earlier way that began a moment ago is still under way: what the record holds of it beyond now is what came next, and nobody may know that
        far = torch.cat([torch.ones_like(have[:, :, :1]), have], 2)
        last = torch.where(far, torch.arange(9, device=dev), 0).cummax(2).values  # the last known place stands for those that are not known
        place = place.gather(2, last[..., None].expand_as(place))
        pads, came = pads * have.repeat_interleave(AHEAD // 8, 2)[..., None], came * have[..., None]
        back = now[:, None] - torch.arange(600, -1, -1, device=dev)  # the last minute, the oldest first
        does = (brain.deed(b["means"][i]) + brain.deed_now(hints_at(b, i, at))) * b["used"][i][..., None]
        for k, v in dict(
            seen=seen.half(), seen_at=seen_at.float(), seen_ok=seen_ok, been_at=o["around"][3][i * T + at].float(), been_ok=o["around"][4][i * T + at], told=b["given"][i, at],
            before_pads=(pads * 100).round().to(torch.int8), before_at=place, before_turn=turn, before_felt=came, before_age=age, before_have=have, before_alike=alike,
            t_way=look("way", back), t_yaw=look("yaw", back), t_pads=((look("pads", back)[..., :4] * (back < now[:, None])[..., None]) * 100).round().to(torch.int8), t_ok=back >= first[:, None],
            does=does.half(), used=b["used"][i], pads=its(b["try_pads"]), way=its(b["try_way"]).float(), events=its(b["try_events"]).float(), worth=its(b["try_worth"]).float(), mine=its(b["try_own"]) > 0, tick=now,
        ).items():
            C[k].append(v.cpu())
        games += [q[int(x)]["game"] for x in i]
        seeds += [q[int(x)]["seed"] for x in i]
        whence += [f] * len(i)
        if num % 20 == 0:
            print(num, len(games), f"{torch.cuda.memory_allocated() / 2**30:.1f} GB", flush=True)
torch.save({k: torch.cat(v) for k, v in C.items()} | dict(games=games, seeds=seeds, whence=whence, keys=keys, pics=pics, abouts=abouts), out)
print(len(games), "moments of", len(set(games)), "games", round(os.path.getsize(out) / 2**30, 1), "GB")
