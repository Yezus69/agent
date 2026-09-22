import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.learn import events, load


def arm(run):
    run = Path(run)
    plan = json.loads((run / "mind" / "body" / "plan.json").read_text())
    X, A, F7, R, V, D = load([run], plan, 10000)
    cost, _ = events(X, F7, R, V, torch.load(run / "mind" / "body" / "certs" / "water.pt", weights_only=False))
    water = ((cost > .5) & V).sum(0) / V.sum(0)
    rows = [json.loads(l) for l in (run / "eval_episodes.jsonl").read_text().splitlines()]
    castle = np.array([r["castle"] >= 0 for r in rows], float)
    course = np.array([r["course"] >= 0 for r in rows], float)
    return {"water": water, "castle": castle, "course": course}


def boot(a, b, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    d = [rng.choice(b, len(b)).mean() - rng.choice(a, len(a)).mean() for _ in range(n)]
    return round(float(b.mean() - a.mean()), 3), [round(float(v), 3) for v in np.percentile(d, [2.5, 97.5])]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base")
    p.add_argument("others", nargs="+")
    a = p.parse_args()
    base = arm(a.base)
    out = {"base": a.base, "base_means": {k: round(float(v.mean()), 3) for k, v in base.items()}}
    for o in a.others:
        other = arm(o)
        out[o] = {k: {"mean": round(float(other[k].mean()), 3), "diff_ci": boot(base[k], other[k])} for k in base}
    print(json.dumps(out, indent=1))
