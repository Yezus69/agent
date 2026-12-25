"""The judge of this problem: the locked room, the clock and the moments of ../foresee, another question: which of the ways is worth taking?
python judge.py SOLUTION.py [open|sealed] [seconds] [card] [seed]"""
import importlib.util
import os
import sys

import numpy as np

DATA = "/dev/shm/swarm/choose"
_ = importlib.util.spec_from_file_location("foresee_judge", os.path.dirname(os.path.abspath(__file__)) + "/../foresee/judge.py")
base = importlib.util.module_from_spec(_)
_.loader.exec_module(base)
base.DATA = DATA
VENV, NEW, exam, judge, together, beats, refs = base.VENV, base.NEW, base.exam, base.judge, base.together, base.beats, base.refs
NOISE = 0.02  # two runs that differ by less than this say nothing
CAP = 12.0  # what one way can bring or cost at most, so that a few deaths do not decide everything


def stakes(x):
    """-> the worth of each way, of a blind pick, of the best way"""
    mine, w = x["mine"], x["worth"].clip(-CAP, CAP)
    return w, np.where(mine, w, 0).sum(1) / mine.sum(1).clip(1), np.where(mine, w, -np.inf).max(1)


def says(x, way, worth):
    """What can be averaged with another's answer: how much it likes each way, against the others of the moment."""
    w, m = np.nan_to_num(worth, nan=-1e6, posinf=1e6, neginf=-1e6).clip(-1e6, 1e6), x["mine"]
    k = m.sum(1, keepdims=True).clip(1)
    mean = np.where(m, w, 0).sum(1, keepdims=True) / k
    sd = np.sqrt((np.where(m, w - mean, 0) ** 2).sum(1, keepdims=True) / k)
    return np.where(m, (w - mean) / (sd + 1e-6), -100).astype(np.float16)


def misses(x, said=None):
    """-> what is lost at each moment against the best way, and how much a blind pick loses"""
    w, blind, best = stakes(x)
    if said is None:
        return best - blind, best - blind
    got = np.take_along_axis(w, np.where(x["mine"], said, -np.inf).argmax(1)[:, None], 1)[:, 0]  # only a way that was asked can be picked
    return best - got, best - blind


def marks(x, way, worth):
    """What the picks lose against the best way there was, as a part of what blind picks lose: all of a game added up, then the mean over the games. 0 always the best way, 1 no better than blind."""
    if not np.isfinite(worth).any():
        return dict(score=None, lines=["no worth was given: predict must return dict(worth=(n, 16))"])
    miss, whole = misses(x, says(x, way, worth))
    games, m, ev = np.array(x["games"]), x["mine"], x["events"].max(2) > 0
    names = sorted(set(games))
    part = lambda q: float(np.mean([miss[q & (games == g)].sum() / whole[q & (games == g)].sum() for g in names if (q & (games == g)).sum() >= 8]))
    each = {g: miss[games == g].sum() / whole[games == g].sum() for g in names}
    pick = np.where(m, says(x, way, worth), -np.inf).argmax(1)
    has = lambda j: ((ev[..., j] & m).any(1), np.take_along_axis(ev[..., j], pick[:, None], 1)[:, 0], (ev[..., j] & m).sum(1) / m.sum(1).clip(1))
    some = {n: has(j) for n, j in (("gain", 0), ("hurt", 1), ("death", 2))}
    quiet = ~some["gain"][0] & ~some["hurt"][0] & ~some["death"][0]
    line = lambda n: f"{some[n][1][some[n][0]].mean():.2f} (blind {some[n][2][some[n][0]].mean():.2f})"
    score = float(np.mean(list(each.values())))
    lines = [
        f"lost {score:.4f}  (0 always the best way, 1 no better than blind)",
        f"  where some way gains something: lost {part(some['gain'][0]):.3f}, takes one that gains {line('gain')} | where some way hurts: lost {part(some['hurt'][0]):.3f}, takes one that hurts {line('hurt')} | "
        f"where some way kills: takes one that kills {line('death')} | where none of these can happen ({quiet.mean():.0%} of moments): lost {part(quiet):.3f}",
        "  by game, best to worst: " + " ".join(f"{v:.2f}" for v in sorted(each.values())),
    ]
    off = miss / np.sum([(games == g) * whole[games == g].mean() for g in names], 0)
    return dict(score=score, off=off.astype(np.float32), lines=lines, right=float(some["gain"][1][some["gain"][0]].mean()), share=1 - score)


base.marks, base.says, base.misses = marks, says, misses

if __name__ == "__main__":
    a = sys.argv[1:] + ["open", "40", "0", "0"][len(sys.argv) - 2 :]
    r = judge(a[0], a[1], float(a[2]), int(a[3]), int(a[4]))
    print("\n".join(r["lines"]), "\nlearned", r.get("took"), "s, whole", r.get("whole"), "s")
