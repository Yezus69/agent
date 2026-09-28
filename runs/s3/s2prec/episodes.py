import glob
import json

import numpy as np

RATE = 6.8


def assign(base):
    L = {e: [len(np.load(f"{base}/eval_trace/e{e:02d}_{k:05d}.npz")["x"]) for k in range(len(glob.glob(f"{base}/eval_trace/e{e:02d}_*.npz")))] for e in range(24)}
    G = {e: np.concatenate([[0], np.cumsum(L[e])[:-1]]) for e in L if L[e]}
    rows = [json.loads(l) for l in open(f"{base}/director.jsonl")]
    rows = [r for r in rows if "answer" in r]
    cand = [[k for k in range(len(L[r["env"]])) if r["tick"] < L[r["env"]][k]] for r in rows]
    arr = [np.array([G[r["env"]][k] + r["tick"] + r["secs"] * RATE for k in c]) for r, c in zip(rows, cand)]
    cost, back = np.zeros(len(arr[0])), []
    for p in range(1, len(arr)):
        m = cost[None, :] + np.abs(arr[p][:, None] - arr[p - 1][None, :])
        back.append(m.argmin(1))
        cost = m.min(1)
    j = int(cost.argmin())
    pick = [j]
    for b in back[::-1]:
        j = int(b[j])
        pick.append(j)
    pick = pick[::-1]
    return [(r, cand[p][pick[p]], float(arr[p][pick[p]])) for p, r in enumerate(rows)]


if __name__ == "__main__":
    for arm in ("on", "on2", "on_decoy", "on_decoy2"):
        base = f"runs/d1/e4/{arm}"
        out = assign(base)
        a = np.array([x[2] for x in out])
        back = np.diff(a)
        seq = {}
        for r, k, _ in out:
            seq.setdefault(r["env"], []).append((k, r["tick"]))
        viol = sum(1 for s in seq.values() for x, y in zip(s, s[1:]) if y < x)
        drill = [json.loads(l) for l in open(f"{base}/drill.jsonl")]
        drill = [d for d in drill if d["src"] == "s2"]
        pts = [(r["env"], k, r["tick"], r["secs"]) for r, k, _ in out if (r["answer"] or {}).get("point")]
        ok = 0
        for d in drill:
            m = [p for p in pts if p[0] == d["env"] and p[1] == d["ep"] and 0 <= d["tick"] - p[2] <= p[3] * 12 + 10]
            ok += bool(m)
        print(arm, len(out), "backsteps>300:", int((back < -300).sum()), "min step", int(back.min()), "env-order violations", viol, "drill s2 goals matched", ok, "/", len(drill), "point rows", len(pts))
