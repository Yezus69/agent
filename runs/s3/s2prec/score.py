import json
import sys
from pathlib import Path

import numpy as np

D = Path("runs/s3/s2prec")


def load(v):
    p = D / "out" / f"{v}.jsonl"
    return {r["i"]: r for r in map(json.loads, open(p))} if p.exists() else {}


def agree(a, b, r=15.0):
    out = {}
    for i in a.keys() & b.keys():
        x, y = dict(a[i]), b[i]
        ok = x["point"] is not None and y["point"] is not None and np.hypot(x["point"][0] - y["point"][0], x["point"][1] - y["point"][1]) <= r
        x["point"] = x["point"] if ok else None
        x["true"] = x["true"] if ok else False
        x["secs"] = max(x["secs"], y["secs"])
        out[i] = x
    return out


def row(name, rs, e):
    if not rs:
        return None
    ids = np.array(sorted(rs))
    s, y = e["set"][ids], e["y"][ids]
    hp = np.array([rs[i]["point"] is not None for i in ids])
    tr = np.array([rs[i]["true"] for i in ids])
    sec = np.array([rs[i]["secs"] for i in ids])
    pos, fs = np.isin(s, ["P", "X"]), s == "P"
    H, R = s == "H", s == "R"
    Rp, Re = R & (y < 500), R & (y >= 500)
    rate = lambda m, v: f"{v[m].sum()}/{m.sum()}"
    fh, frr = (hp & ~tr)[H].mean() if H.any() else np.nan, (hp & ~tr)[R].mean() if R.any() else np.nan
    rec = tr[pos].mean() if pos.any() else np.nan
    tp, fp = rec * 11, fh * 95 + frr * 1034
    return (f"| {name} | {len(ids)} | {tr.sum()}/{hp.sum()} = {tr.sum() / max(1, hp.sum()):.2f} | {rate(pos, tr)} = {rec:.2f} | {rate(fs, tr)} | {rate(H, hp & ~tr)} = {fh:.2f} | "
            f"{rate(R, hp & ~tr)} = {frr:.3f} ({rate(Rp, hp & ~tr)} pit, {rate(Re, hp & ~tr)} else) | {tp / max(1e-9, tp + fp):.2f} | {np.median(sec):.1f} / {np.percentile(sec, 90):.1f} |")


def main(vs):
    z = np.load(D / "evalset.npz")
    e = {k: z[k] for k in ("set", "y")}
    first = [int(v[1:]) for v in vs if v.startswith("@")]
    vs = [v for v in vs if not v.startswith("@")]
    keep = set(np.random.default_rng(1).permutation(len(e["set"]))[:first[0]].tolist()) if first else None
    print("| variant | frames | precision (true/points) | recall P+X | recall P (frame set) | false on hard neg | false on random neg | est. precision at E4 mix | latency p50 / p90 s |")
    print("|---|---|---|---|---|---|---|---|---|")
    runs = {v: load(v) for v in vs if "&" not in v}
    for v in vs:
        rs = agree(*(runs.get(u) or load(u) for u in v.split("&"))) if "&" in v else runs[v]
        r = row(v, {i: q for i, q in rs.items() if keep is None or i in keep}, e)
        if r:
            print(r)


if __name__ == "__main__":
    main(sys.argv[1:] or ["V0", "V1", "V2", "V3", "V4", "V0b", "V0&V0b"])
