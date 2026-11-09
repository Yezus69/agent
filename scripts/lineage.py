import collections
import json
import sys
from pathlib import Path

import numpy as np


def rows(path):
    return [json.loads(l) for l in open(path)] if path.exists() else []


def tenures(cards, arm):
    out, owner = [], {}
    for card in cards:
        for run in sorted(Path(card).glob(f"{arm}*/config.json")):
            d = run.parent
            k = int(json.loads(run.read_text())["pop_proc"])
            T = int(json.loads((d / "meta.json").read_text())["ticks"]) if (d / "meta.json").exists() else 0
            seed = int(json.loads(run.read_text())["seed"])
            ev = rows(d / "events.jsonl")
            pr = json.loads((d.parent / f"post_read_{d.name}.json").read_text()) if (d.parent / f"post_read_{d.name}.json").exists() else {}
            pounds = collections.Counter((int(b), int(t)) for t, b in pr.get("pounds", {}).get("ticks", []))
            if not owner or k not in {kk for kk, _ in owner}:
                for b in range(32):
                    owner.setdefault((k, b), {"id": (seed * 100 + k) * 10 ** 7 + b + 1, "parent": -1, "from": 0, "why": "founder"})
            cur = {b: dict(owner[(k, b)], start=0) for b in range(32)}
            stars = collections.Counter(int(e["id"]) for e in ev if e["kind"] == "pop_star")
            for e in [e for e in ev if e["kind"] == "birth"]:
                b, t = int(e["body"]), int(e["tick"])
                out.append(cur[b] | {"card": Path(card).parent.name, "proc": k, "body": b, "end": t})
                cur[b] = {"id": int(e["id"]), "parent": int(e["parent"]), "start": t, "why": e["why"]}
            for b in range(32):
                out.append(cur[b] | {"card": Path(card).parent.name, "proc": k, "body": b, "end": T})
                owner[(k, b)] = {kk: cur[b][kk] for kk in ("id", "parent", "why")}
            for r in out:
                if r["card"] == Path(card).parent.name and r["proc"] == k and "pounds" not in r:
                    r["pounds"] = sum(n for (b, t), n in pounds.items() if b == r["body"] and r["start"] <= t < r["end"])
                    r["stars"] = stars.get(r["id"], 0)
    return out


def summary(ts):
    by = collections.defaultdict(lambda: collections.Counter())
    for r in ts:
        g = by[r["why"]]
        g["body_h"] += (r["end"] - r["start"]) / 36000
        g["pounds"] += r["pounds"]
        g["stars"] += r["stars"]
        g["tenures"] += 1
    return {w: dict(c) | {"pounds_per_bh": round(c["pounds"] / max(c["body_h"], 1e-9), 3), "stars_per_100bh": round(100 * c["stars"] / max(c["body_h"], 1e-9), 2)}
            for w, c in by.items()}


if __name__ == "__main__":
    cards = sys.argv[1:]
    print(json.dumps({arm: summary(tenures(cards, arm)) for arm in ("evolve", "control")}, indent=1))
