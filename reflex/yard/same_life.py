"""python reflex/yard/same_life.py [RUN] [--first 42 --last 63 --card 2 --lives 60]: whatever the school does in whatever order, every life must stay whole.

Lives are taken out of the school's crowd and played again side by side in lock step, with the same pads: every picture, every
number, every wish, every reward and what it was told about the names of the things in sight must be the same. (Some pictures may differ
in a few far dots: a mesh that is new gets its coarser forms after the first picture that shows it from afar. And once, on 26 December, a life of pocket_kingdom had other
numbers from its first moment on, with the same rewards; 600 further births of it were all alike. Nobody knows why.) The net does not learn meanwhile (rate 0): when it studies a round it meets
each moment again and must want to do what it did there (kl 0), or picture, memory, notes and pad were not of one moment."""
import hashlib
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from reflex import school  # noqa: E402
from reflex.body import pads  # noqa: E402
from reflex.yards import Yards  # noqa: E402

mark = lambda picture: int.from_bytes(hashlib.blake2b(picture.tobytes(), digest_size=7).digest(), "little")


class Crowd(school.Room):
    def __init__(self, *a):
        super().__init__(*a)
        self.opt.param_groups[0]["lr"] = 0.0
        self.born, self.open, self.lives, self.kl = [[] for _ in range(self.n)], {}, [], []

    def begin(self, i):
        super().begin(i)
        s = self.yards.slot[i]
        self.born[i].append(dict(game=int(self.plays[i]), seed=int(s["seed"]), hard=(int(s["hard"]) + 0.5) / 1000, late=int(self.late[i])))

    def clear(self, r):
        """A round is about to be given away: what stands there about every second pupil goes to its life"""
        T, who = self.a.span, slice(0, self.n, 2)
        rows = school.named(self.paper["floats"][r, :T, who], self.floats) | school.named(self.paper["longs"][r, :T, who], self.longs)
        rows = {k: rows[k].cpu().numpy() for k in ("pay", "end", "on", "first", "truth", "act", "goal")}
        see, sight = self.paper["see"][r, 1:T + 1, who].cpu().numpy(), self.paper["sight"][r, :T, who].cpu().numpy()
        for j, i in enumerate(range(self.n)[who]):
            for t in range(T):
                if rows["first"][t, j]:
                    self.open[i] = dict(self.born[i].pop(0), rows=[])
                if i in self.open:
                    self.open[i]["rows"].append({k: x[t, j].copy() for k, x in rows.items()} | dict(see=mark(see[t, j]), sight=sight[t, j].copy()))
                    if rows["end"][t, j]:
                        self.lives.append(self.open.pop(i))
        self.kl.append(self.piece[1][0].item())
        self.stop = len(self.lives) >= self.a.lives
        super().clear(r)


def crowd(rank, a):
    school.Room = Crowd
    keep = Crowd.run

    def run(self):
        keep(self)
        torch.save(dict(games=self.games, lives=self.lives, texts=self.words.text, kl=self.kl), Path(a.home) / "lives.pt")
    Crowd.run = run
    school.main(rank, a)


def alone(a):
    x = torch.load(Path(a.home) / "lives.pt", weights_only=False)
    lives, n, bad, rows, named = x["lives"], len(x["lives"]), 0, 0, 0
    y = Yards(x["games"], n, "same_life", groups=1, wide=64, exe=school.ROOT / a.engine, draws=True, names=True, logs=Path(a.home) / "alone")
    try:
        for i, l in enumerate(lives):
            y.start(i, l["game"], seed=l["seed"], hard=l["hard"])
        while (y.slot["ready"] != 1).any():
            y.look(0)
            time.sleep(0.01)
        fight, late, before = np.array([x["games"][l["game"]] in school.FIGHTS for l in lives]), np.array([l["late"] for l in lives]), np.zeros((n, 96))
        texts, listed, called = np.array(x["texts"], object), np.full(n, -1), [[] for _ in lives]
        differ, stick, look, bits = [dict() for _ in lives], np.zeros((n, 2), int), np.zeros((n, 2), int), np.zeros(n, int)
        for t in range(max(len(l["rows"]) for l in lives)):
            y.go(0, stick, look, bits, late)
            y.wait(0)
            truth = y.truth.copy()
            pay, _ = school.worth(truth, before, np.full(n, t == 0), fight, a)
            before, tame = truth.astype(float), school.Room.tame(torch.from_numpy(truth).to(a.cards[0])).cpu().numpy()
            for i, l in enumerate(lives):
                if t >= len(l["rows"]):
                    y.slot["ready"][i] = 0
                    continue
                row, wish = l["rows"][t], y.wish(i)
                if y.names["changes"][i] != listed[i]:
                    listed[i], called[i] = y.names["changes"][i], np.array([""] + y.called(i), object)
                seen, word = y.names["seen"][i], row["sight"][:, 0]
                same = dict(picture=mark(y.rgb[i]) == row["see"], numbers=(tame[i] == row["truth"]).all(), reward=pay[i] == row["pay"],
                            wish=(f"{wish[0]} the foe" if fight[i] else f"{wish[0]}: {wish[1]}"[:80]) == texts[row["goal"]],
                            things=((word == 0) | (texts[word] == called[i][seen["name"]])).all() and (seen["cells"].view(np.int32) == row["sight"][:, 1:]).all())
                for k in [k for k, v in same.items() if not v]:
                    differ[i][k] = differ[i].get(k, 0) + 1
                rows += 1
                (stick[i],), (look[i],), (bits[i],) = pads(row["act"][None])
        for l, d in sorted(zip(lives, differ), key=lambda z: z[0]["game"]):
            named += sum(int((row["sight"][:, 0] > 0).sum()) for row in l["rows"])
            bad += not (set(d) <= {"picture"} and d.get("picture", 0) < 0.05 * len(l["rows"]))
            print(f"{x['games'][l['game']]:18s} seed {l['seed']:8d} {len(l['rows']):4d} moments  {'the same' if not d else f'DIFFERENT: {d}'}")
    finally:
        y.close()
    print(f"{n} lives of {len({l['game'] for l in lives})} games, {rows} moments, {named} things named: {bad} lives differ. The net, meeting {len(x['kl'])} rounds again: kl at most {max(map(abs, x['kl'])):.1e}")
    return bad


if __name__ == "__main__":
    p = school.options()
    p.add_argument("--lives", type=int, default=60)
    p.add_argument("--net", default="", help="a run whose net plays")
    p.set_defaults(eyes=1, games=["all"], pupils=256, pieces=4, steps=4, hours=0.2, port=29591, rate=0.0, engine="runs/lab/worlds/20261223/engine/yardgodot_soft")
    a = p.parse_args()
    a.home = str(school.ROOT / "runs/lab/reflex" / a.name)
    shutil.rmtree(a.home, ignore_errors=True)
    Path(a.home).mkdir(parents=True)
    if a.net:
        shutil.copy(school.ROOT / "runs/lab/reflex" / a.net / "last.pt", a.home)
    mp.spawn(crowd, (a,), len(a.cards))
    sys.exit(alone(a) > 0)
