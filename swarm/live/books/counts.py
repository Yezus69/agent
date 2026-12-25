"""The simplest rival: no net at all, only counting which word goes with which end (naive Bayes, for each act by itself). First sight, no notebook. And which kind of words carries it.
python counts.py FOLDER_WITH_THE_BOOKS SHEETS"""
import glob, os, random, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import words
FOLD, SHEETS = sys.argv[1:3]; BAN = ("mario", "luigi", "yoshi", "wario", "toad", "peach", "bowser", "donkey kong", "smash bros", "giana", "supertux", "elden ring", "fortnite")
G = {}
for f in sorted(glob.glob(f"{FOLD}/*-*/answer.md")):
    for n, p in words.read(open(f).read())[0]:
        n = words.plain(n)
        if not any(b in n for b in BAN): G.setdefault(n, []).append(p)
S = {"mario": [], "elden": []}
for f in sorted(glob.glob(f"{SHEETS}/*/answer.md")):
    for n, p in words.read(open(f).read())[0]: S["mario" if "mario" in n.lower() else "elden"] += p[:96]
NL, NA, NE = len(words.LOOK), len(words.ACT), len(words.END); W = {w: i for i, w in enumerate(words.LOOK)}
KIND = set(words.LOOK[words.LOOK.index("person"):words.LOOK.index("glows")]); DOES = set(words.LOOK[words.LOOK.index("glows"):words.LOOK.index("on-ground")])
def fit(games, use):
    c = np.zeros((NA, NE)); w = np.zeros((NA, NE, NL))
    for n in games:
        for p in G[n]:
            for l, a, e in p:
                i, j = words.ACT.index(a), words.END.index(e); c[i, j] += 1
                for x in l:
                    if x in use: w[i, j, W[x]] += 1
    return c, w
def right(m, use, pages):
    c, w = m; P = np.log((w + .3) / (c[..., None] + .6)); ok = 0
    for l, a, e in pages:
        i = words.ACT.index(a); s = np.log(c[i] + .3) + sum((P[i, :, W[x]] for x in l if x in use), np.zeros(NE)); ok += s.argmax() == words.END.index(e)
    return ok / len(pages)
ALL = set(words.LOOK)
print(len(G), "games;  share right at first sight, Mario 64 / Elden Ring")
for K in (10, 30, 100, 300, 1000):
    r = [[right(m, ALL, S[t]) for t in ("mario", "elden")] for s in range(6) for m in [fit(random.Random(s).sample(sorted(G), K), ALL)]]; print(f"{K:5d} games: " + " / ".join(f"{x:.3f}" for x in np.mean(r, 0)))
for name, use in (("only what kind of thing it is (coin, door, monster ...)", KIND), ("only what it does (moves, glows, chases me ...)", DOES), ("kind and doing", KIND | DOES), ("only size, shape, stuff, colour, place", ALL - KIND - DOES), ("nothing: the most frequent end for the act", set())):
    m = fit(sorted(G), use); print(f"all games, {name}: " + " / ".join(f"{right(m, use, S[t]):.3f}" for t in ("mario", "elden")))
