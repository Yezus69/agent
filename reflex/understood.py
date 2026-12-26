"""python -m reflex.understood RUN: what does a frozen net make of words, and what does it notice, in games it has never practised and with things nobody has
ever named to it?

FOUND: in how many pictures the place it points at shows the thing that is named, and in how many it would for the name of another thing in the picture.
OBEYED: in the playroom something else is wanted every few seconds, elsewhere there are errands. How often is the first thing it comes to the one that was
named, and how many errands does it do; how often is that so when it is told the name of another thing that is there (then only chance and the place speak
for the right one); how often would it be so by chance.
NOTICED: whether it knows that it was hurt, came on, got something good, struck a foe, lost a life, at once or up to two pictures later: how many such
moments there were, the chance that it is surer of such a moment than of another one, and how many it knows at one false alarm in a thousand moments."""
import argparse
import os
import time

import numpy as np
import torch

from reflex import yards
from reflex.body import Body, draw, pads
from reflex.school import FIGHTS, HELD, PLAIN, ROOM, ROOT
from reflex.words import Words
from reflex.yards import BUTTONS, ENDED, Yards

SENSES = ["hurt", "gain", "treat", "struck", "died"]
KNOWN = ["moss_wardens", "iron_ring", "pocket_kingdom", "beast_valley", "last_street", "clock_tower", "wide_ashes", "ember_mine", "lantern_house", "bring_it"]


@torch.no_grad()
def play(body, words, games, lives, a, cpus):
    """Lives of these games side by side, each twice: told the name of what is wanted, and that of another thing. -> what came of them, a row for each"""
    dev, plays, T, rng = words.device, np.repeat(np.arange(len(games)), lives), a.seconds * 10, np.random.default_rng(a.seed)
    n = len(plays)
    wrong = np.arange(n) % 2 == 1
    y = Yards(games, n, f"understood_{os.getpid()}", groups=1, wide=len(cpus), boot=cpus, play=cpus, draws=True, names=True, exe=ROOT / a.engine)
    sure, event, there, found = np.zeros((5, T, n), np.float32), np.zeros((5, T, n), bool), np.zeros((T, n), bool), np.zeros((n, 4))
    try:
        while (y.sleeper["state"][:len(games)] != 1).any():
            time.sleep(0.05)
        ids = [words.ids([y.card(k)["buttons"].get(b, "") for b in BUTTONS]) for k in range(len(games))]
        mean, which = words.mean[torch.tensor(ids, device=dev)], torch.from_numpy(plays).to(dev)
        for i in range(n):
            y.start(i, int(plays[i]), seed=a.seed * 1000 + i // 2, hard=0.5)
        while (y.slot["ready"] != 1).any():
            y.look(0)
            time.sleep(0.01)
        fight, foe, on = np.array([g in FIGHTS for g in games])[plays], np.zeros(n), np.ones(n, bool)
        memory, last, before = torch.zeros(n, body.size, device=dev), torch.zeros(n, 3, dtype=torch.long, device=dev), None
        goal, thing, wishes, listed, own, called = np.zeros(n, int), np.zeros(n, int), np.full(n, -1), np.full(n, -1), [[] for _ in range(n)], np.zeros((n, 2048), int)
        for t in range(T):
            for i in np.flatnonzero(on & (y.names["changes"] != listed)):
                names, listed[i] = y.called(i), y.names["changes"][i]
                called[i, 1:1 + len(names)] = words.ids(names)
                own[i] = own[i] or names  # the first list holds what the game speaks of, later ones the rest of what is there
            for i in np.flatnonzero(on & (y.page["wishes"] != wishes)):
                (verb, what, *_, name), wishes[i] = y.wish(i), y.page["wishes"][i]
                others = [x for x in own[i] if x != name]
                if wrong[i] and others and not fight[i]:
                    what = name = str(rng.choice(others))
                goal[i], thing[i] = words.ids([f"{verb} the foe" if fight[i] else f"{verb}: {what}"[:80], "" if fight[i] else name])
            see, shown, x = torch.from_numpy(y.rgb.copy()).to(dev), y.names["seen"].copy(), y.truth
            before = see if before is None else before
            with torch.autocast("cuda", torch.bfloat16):
                seen, keys = body.see(see, before, words.mean[thing])
                memory = body.remember(seen, words.mean[goal], last, memory).float()
                h = body.settle(memory)
                act = draw(*body.hands(h, h.new_zeros(n, body.think[0].in_features - body.size), last, mean, which))
                best = body.find.score(keys, words.mean[called[np.arange(n)[:, None], shown["name"]]])[..., :-1].argmax(-1).cpu().numpy()
                feels = torch.cat([body.feel(h)[:, :1], body.notice(h)], -1).float().T
            last, before = act, see
            shows = on[:, None] & (shown["name"] > 0) & (shown["dots"] > 0)
            hit = lambda place: np.take_along_axis(shown["cells"], place[..., None] // 32, 2)[..., 0] >> (place % 32).astype(np.uint32) & 1
            both = shows & np.roll(shows, 1, 1)
            found += np.stack([shows.sum(1), (hit(best) * shows).sum(1), both.sum(1), (hit(np.roll(best, 1, 1)) * both).sum(1)], 1)
            less, foe = fight & (x[:, PLAIN + 7] < foe), x[:, PLAIN + 7].copy()
            sure[:, t], there[t] = feels.cpu().numpy(), on & (t > 0)
            event[:, t] = [x[:, yards.HURT] > 0, x[:, yards.GAIN] > 0, x[:, yards.TREAT] > 0, (x[:, yards.STRUCK] > 0) | less, (x[:, yards.DIED] > 0) | (x[:, ENDED] == 1)]
            y.go(0, *pads(act.cpu().numpy()), late=1, who=on)
            y.wait(0)
            on &= y.truth[:, ENDED] == 0
        return np.array([g.split(":")[0] for g in games])[plays], wrong, found, y.names["score"].copy(), sure, event, there
    finally:
        y.close()


def noticed(sure, event, there):
    """[T, n] each -> how many events; the chance that it is surer of one than of another moment; how many it knows at one false alarm in 1,000"""
    late = lambda x, k, none: np.concatenate([x[k:], np.full_like(x[:k], none)])
    sure = np.where(there, sure, -np.inf)
    most, close = np.maximum.reduce([sure, late(sure, 1, -np.inf), late(sure, 2, -np.inf)]), event.copy()  # the surest of three pictures
    for k in (1, 2):
        close |= late(event, k, False)
        close[k:] |= event[:-k]
    yes, no = most[event & there], np.sort(most[there & ~close])
    if len(yes) < 10 or len(no) < 1000:
        return f"{len(yes):5d}    -      - "
    below = (np.searchsorted(no, yes) + np.searchsorted(no, yes, "right")) / 2
    return f"{len(yes):5d} {below.mean() / len(no):.3f} {(yes > no[-1 - len(no) // 1000]).mean():6.1%}"


def main(a):
    dev, cpus = f"cuda:{a.card}", [c + t for c in range(a.first, a.last) for t in (0, 64)]
    torch.cuda.set_device(dev)
    os.sched_setaffinity(0, cpus)
    s = torch.load(ROOT / "runs/lab/reflex" / a.run / a.weights, map_location=dev, weights_only=True)
    body, words, rows = Body(0, 96, len(s["net"]["settle.weight"]), finds=True).to(dev).eval(), Words(dev), []
    body.load_state_dict(s["net"], strict=False)
    games = [f"{ROOM}:stock={k}:held" for k in range(a.rooms)] + a.games
    for k in range(0, len(games), a.wave):  # a few at a time, or it needs too much memory
        rows.append(play(body, words, games[k:k + a.wave], a.lives, a, cpus))
    name, wrong = (np.concatenate([r[k] for r in rows]) for k in (0, 1))
    found, score = (np.concatenate([r[k] for r in rows]) for k in (2, 3))
    sure, event, there = (np.concatenate([r[k] for r in rows], -1) for k in (4, 5, 6))
    print(f"{a.run}, {s['played'] / 1e6:.1f} million moments of practice")
    share = lambda x, k: x[k].sum() / max(x[k - 1].sum(), 1)
    held, rooms = np.isin(name, HELD), name == ROOM
    for title, who in {"playroom, kinds never named": rooms, "games never practised": held, "games it practises": ~held & ~rooms}.items():
        x = found[who].T
        print(f"FOUND   {title:28s} {share(x, 1):6.1%} of {int(x[0].sum())}, by chance {share(x, 3):.1%}")
    for title, who in {"playroom, kinds never named": rooms, "games never practised": held, "games it practises": ~held & ~rooms}.items():
        right, other = score[who & ~wrong].sum(0), score[who & wrong].sum(0)
        line = f"OBEYED  {title:28s} {right[1] / max(right[0], 1):6.1%} of {int(right[0])}, told another thing's name {other[1] / max(other[0], 1):.1%} of {int(other[0])}, by chance {(right[2] + other[2]) / max(right[0] + other[0], 1):.1%}"
        print(line + (f" | errands done {right[4] / max(right[3], 1):.1%} of {int(right[3])}, told another thing's name {other[4] / max(other[3], 1):.1%} of {int(other[3])}" if not rooms[who].all() else ""))
    print("NOTICED " + " " * 28 + " | ".join(f"{k:>6s}  AUC known  " for k in SENSES))
    for title, who in ({"games never practised": held, "games it practises": ~held & ~rooms, "playroom": rooms} | ({g: name == g for g in dict.fromkeys(name)} if a.each else {})).items():
        print(f"        {title:28s}" + " | ".join(noticed(sure[j][:, who], event[j][:, who], there[:, who]) for j in range(5)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--weights", default="last.pt")
    for key, x in dict(card=2, first=57, last=63, rooms=4, lives=8, seconds=60, seed=1, wave=3).items():
        p.add_argument(f"--{key}", type=int, default=x)
    p.add_argument("--games", nargs="*", default=HELD + KNOWN, help="besides the playrooms")
    p.add_argument("--each", action="store_true", help="what it notices game by game")
    p.add_argument("--engine", default="runs/lab/worlds/20261223/engine/yardgodot_soft")
    main(p.parse_args())
