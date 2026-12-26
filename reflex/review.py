"""The best lives, looked at again with today's eyes.

The way and the eye that names its places change while practice goes on, and what was noted in a life an hour ago no longer fits them. Here
the best lives are played once more, in the dark except for the pictures that the judge wants, and their places are noted anew. The lives
that came to the end also show which places the eye really recognises: a step that it misses in most of them teaches nothing."""
import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from reflex.games import game
from reflex.learn import LOOK, OVER, Way, mark
from reflex.net import NAMES
from reflex.sense import Judge

ROOT = Path(__file__).resolve().parents[1]


class Review:
    def __init__(self, a):
        self.a, self.home, self.dev, self.n = a, ROOT / "runs/lab/reflex" / a.name, f"cuda:{a.card}", a.games
        self.pad = game(a.game).pad
        self.fleet = game(a.game).fleet(self.n, f"/dev/shm/reflex_{a.name}_review", groups=1, wide=len(a.cpus), boot=a.cpus, play=a.cpus)
        self.judge, self.way = Judge(self.home, self.dev), Way(self.n)

    def look(self, lives):
        """-> for each life when it came to which place, as the judge sees it now, and all the names that it knew somewhere in it"""
        f, way, n, m = self.fleet, self.way, self.n, len(lives)
        for i, x in enumerate(lives):
            f.restart(i, self.home / x["save"] if x["save"] else None, seed=x["seed"], idle=x["idle"], late=x["late"])
            way.begin(i, x["star"])
        f.go(0, np.zeros((n, len(self.pad.sizes)), int), who=False)
        while not (f.slot["ready"][:m] == 1).all():
            time.sleep(0.001)
        ends = np.array([len(x["pads"]) for x in lives])
        # a life sees its first picture before it presses anything: one empty pad comes first
        act = np.zeros((ends.max() + 1, n, len(self.pad.sizes)), int)
        for i, x in enumerate(lives):
            act[1:ends[i] + 1, i] = self.pad.unpack(x["pads"])
        # a life that has gone through another star first belongs to this one only from then on
        born = np.array([x.get("born", 0) for x in lives])
        when, on, knew = [{} for _ in lives], np.zeros(n, bool), torch.zeros(m, NAMES, dtype=torch.bool, device=self.dev)
        for t in range(ends.max() + 1):  # after so many pads
            on[:m] = t <= ends
            show = t % LOOK == 0
            f.slot["blind"] = not show
            f.go(0, act[t], who=on)
            f.wait(0)
            i = np.flatnonzero(on[:m] & (t >= born)) if show else []
            if len(i):
                rgb = torch.from_numpy(f.rgb[i]).to(self.dev)
                tokens = self.judge.tokens(rgb)
                sure = self.judge.head(tokens).softmax(-1) > 0.45  # what it takes to know a place where it is expected
                knew[torch.from_numpy(i).to(self.dev), :sure.shape[1]] |= sure
                name = self.judge.look(rgb, torch.from_numpy(way.expect(i)).to(self.dev), tokens)[0].cpu().numpy()
                gain, _ = way.judge(i, name)
                for q in i[gain > 0]:
                    when[q].setdefault(way.keys[way.star[q]][way.at[q] - 1], t)
        return list(zip(when, [torch.nonzero(row).flatten().tolist() for row in knew]))

    def ways(self):
        ladder = json.loads((self.home / "ladder.json").read_text())["stars"]
        return ladder, [(x["steps"], x.get("must"), x.get("bridge")) for x in ladder]

    def run(self):
        seen, done, start = None, {}, 0
        while not (self.home / "STOP").exists():
            if not all((self.home / f).exists() for f in ("ladder.json", "sense.pt", "best.pt")):  # a new game: nobody has come anywhere yet
                time.sleep(3)
                continue
            ladder, now = self.ways()
            if now == seen and time.time() - start < self.a.every:  # at once when a way has changed, else now and then
                time.sleep(3)
                continue
            start = time.time()
            self.judge.refresh()
            if now != seen:
                self.way.load(ladder)
                changed = [k for k, x in enumerate(now) if seen is None or k >= len(seen) or x != seen[k]]
                seen, done = now, {k: v for k, v in done.items() if k[0] % OVER not in changed}
            rows = [x for x in torch.load(self.home / "best.pt", weights_only=False) if x["star"] % OVER < len(ladder)]
            rows.sort(key=lambda x: done.get(mark(x), (0,))[0])  # those that were looked at longest ago
            for k in range(0, min(len(rows), self.a.many), self.n):
                part = sorted(rows, key=lambda x: len(x["pads"]))[k:k + self.n] if len(rows) <= self.a.many else rows[k:k + self.n]
                for x, seen_ in zip(part, self.look(part)):
                    done[mark(x)] = (time.time(), *seen_)
                if (self.home / "STOP").exists():
                    break
            done = {k: v for k, v in done.items() if k in {mark(x) for x in rows}}
            torch.save({k: v[1] for k, v in done.items()}, self.home / "review.tmp")
            os.replace(self.home / "review.tmp", self.home / "review.pt")
            # of the lives that came to the end of their way: how often is each place recognised?
            told = []
            for star, keys in enumerate(self.way.keys[:len(ladder)]):
                whole = [knew for (s, *_), (_, when, knew) in done.items() if s == star and keys and keys[-1] in when]
                told.append(dict(lives=sum(s == star for s, *_ in done), whole=len(whole), seen={y: round(k / len(whole), 2) for y, k in Counter(y for knew in whole for y in knew).items()}))
            (self.home / "seen.tmp").write_text(json.dumps(told))
            os.replace(self.home / "seen.tmp", self.home / "seen.json")
            print(time.strftime("%H:%M:%S"), f"{len(done)} lives, {time.time() - start:.0f} s |", " | ".join(f"way {k}: {x['whole']} of {x['lives']} whole, missed " + ", ".join(
                f"{y} {100 - 100 * x['seen'].get(j, 0):.0f}%" for j, y in zip(ladder[k]["steps"], ladder[k]["names"]) if x["whole"] and x["seen"].get(j, 0) < 0.5) for k, x in enumerate(told)), flush=True)
        self.fleet.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--game", default="sm64")
    p.add_argument("--card", type=int, default=2)
    p.add_argument("--games", type=int, default=64)
    p.add_argument("--many", type=int, default=1024, help="so many lives in one go")
    p.add_argument("--every", type=float, default=180)
    first = int(os.environ.get("FIRST", 0))  # the first processor of the learner whose helper this is
    p.add_argument("--cpus", type=int, nargs="*", default=[c + t for c in range(first + 11, first + 19) for t in (0, 64)])
    Review(p.parse_args()).run()
