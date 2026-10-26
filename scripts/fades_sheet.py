import argparse
import json
from pathlib import Path

import numpy as np

import senses


def main():
    ap = argparse.ArgumentParser(description="a contact sheet of the fades couch.agent.climb called online (deaths, game overs, paid and unpaid arrivals), from a run's plans.jsonl, to look at")
    ap.add_argument("run")
    ap.add_argument("--out", required=True)
    ap.add_argument("--each", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    run, rng = Path(a.run), np.random.default_rng(a.seed)
    rows = [r for r in map(json.loads, open(run / "plans.jsonl")) if r.get("kind") == "fade"]
    groups = {"death": [r for r in rows if r["fade_kind"] == "death" and not r.get("gameover")], "game over": [r for r in rows if r.get("gameover")],
              "paid arrival": [r for r in rows if r["paid"]], "unpaid arrival": [r for r in rows if r["fade_kind"] == "arrival" and not r["paid"]]}
    pick = []
    for name, g in groups.items():
        for j in sorted(rng.permutation(len(g))[:a.each]):
            r = g[j]
            pick.append((str(run), r["body"], (r["a"] - 20, r["a"], r["b"] + 5, r["b"] + 45), f"{name}: fade {r['a']}-{r['b']}, scene distance {r.get('dist')}"))
    senses.film(pick, a.out, k=None)
    print(json.dumps({k: len(v) for k, v in groups.items()}))


if __name__ == "__main__":
    main()
