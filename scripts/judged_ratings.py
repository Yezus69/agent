import argparse
import json
import os
from pathlib import Path

import numpy as np


def anchors(row, k=24):
    ks = list(range(row["born"], row["end"] + 1, 10))
    kk = [ks[s] for s in sorted(set(np.linspace(0, len(ks) - 1, min(row["frames"], len(ks))).round().astype(int).tolist()))]
    pr = row["progress"]
    got = [(t, pr[n]) for n, t in enumerate(kk) if n < len(pr)]
    return [got[q] for q in sorted(set(np.linspace(0, len(got) - 1, min(k, len(got))).round().astype(int).tolist()))]


def reviews(run):
    return [r for r in (json.loads(x) for x in open(Path(run) / "judge.jsonl") if x.strip()) if r.get("kind") == "review" and r.get("pairs", 0) > 0]


def side(z, anc, margin):
    t, v = np.array([a for a, _ in anc], np.int64), np.array([b for _, b in anc], np.float32)
    if len(t) != len(z["xs"]):
        return None, "anchor count"
    d = v[z["ia"]] - v[z["ib"]]
    want = np.where(d > margin, 1.0, np.where(d < -margin, 0.0, 0.5))
    edge = np.abs(np.abs(d) - margin) <= 0.051
    if not np.allclose(want[~edge], z["y"][~edge]):
        return None, "labels disagree with the ratings"
    return {"ts": t, "rs": v}, None


def main():
    ap = argparse.ArgumentParser(description="hard-link a run's judged chunks into a new folder and add, beside each review chunk, r<n>.npz with its anchors' ticks and the thinker's ratings (rebuilt from judge.jsonl and checked against the chunk's labels)")
    ap.add_argument("--run", required=True, help="the run whose judged/ to convert (its judge.jsonl rows map to its own review chunks in order)")
    ap.add_argument("--boot", default="", help="the run its first chunks were hard-linked from, converted the same way (recursively through its config's judged_boot)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--margin", type=float, default=1.0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = [Path(a.run)] + ([Path(a.boot)] if a.boot else [])
    ino = {}
    for r in runs[::-1]:
        rows, chunks = reviews(r), sorted((r / "judged").glob("c*.npz"))
        own = [p for p in chunks if p.stat().st_ino not in ino]
        rev = [p for p in own if "xs" in np.load(p).files]
        if len(rev) != len(rows):
            raise SystemExit(f"{r}: {len(rev)} own review chunks but {len(rows)} reviews in judge.jsonl")
        for p, row in zip(rev, rows, strict=True):
            ino[p.stat().st_ino] = row
    stats = {"chunks": 0, "reviews": 0, "pairwise": 0, "bad": {}}
    for p in sorted((Path(a.run) / "judged").glob("c*.npz")):
        q = out / p.name
        if not q.exists():
            os.link(p, q)
        stats["chunks"] += 1
        row = ino.get(p.stat().st_ino)
        if row is None:
            stats["pairwise"] += 1
            continue
        with np.load(p) as z:
            s, why = side(z, anchors(row, len(z["xs"])), a.margin)
        if s is None:
            stats["bad"][p.name] = why
            continue
        np.savez(out / ("r" + p.name[1:]), **s)
        stats["reviews"] += 1
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
