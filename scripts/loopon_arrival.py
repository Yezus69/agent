import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(1, "/home/yezus/agent/runs/s5/learner/eval")
from common import STORES, telem
from couch.agent.archive import Archive
from couch.agent.recall import INF, Recall

OUT = Path("/home/yezus/agent/runs/s5/loopon")
DEV = torch.device(sys.argv[1] if len(sys.argv) > 1 else "cuda:0")
RADII = (0, 5, 10, 20, 30, 40, 50, 60, 70, 80, 100, 160)
NEAR, FAR, PER = 300.0, 1000.0, 6000


def boot(hit, body, rng, B=2000):
    ub = np.unique(body)
    if not len(ub):
        return None
    idx = {b: np.flatnonzero(body == b) for b in ub}
    vals = []
    for _ in range(B):
        pick = np.concatenate([idx[b] for b in rng.choice(ub, len(ub))])
        vals.append(hit[pick].mean() if len(pick) else np.nan)
    return [round(float(np.nanpercentile(vals, 5)), 3), round(float(np.nanpercentile(vals, 95)), 3)]


def main():
    t0 = time.time()
    A = Archive([str(Path("/home/yezus/agent") / s) for s in STORES])
    rec = Recall(A, DEV, build=False)
    rec.load(torch.load("/home/yezus/agent/runs/s5/recall/index13.pt", weights_only=False))
    held = np.zeros(rec.N, bool)
    for s in range(len(A.runs)):
        m = rec.S == s
        held[m] = np.isin(rec.B[m], A.bodies["held"][s])
    rec.F[torch.as_tensor(np.flatnonzero(held), device=DEV)] = 0
    for x in (rec.nxt, rec.prv):
        x[held] = -1
        x[(x >= 0) & held[np.maximum(x, 0)]] = -1
    rec.pairs = rec.pairs[~held[rec.pairs].any(1)]
    rec.S = np.where(held, -1, rec.S).astype(np.int32)
    rec.lookup = {}
    rec.graph()
    chain = json.load(open(OUT / "chain.json"))
    slugs = chain["slugs"]
    names = [x["goal"] for x in chain["answer"]["chain"]]
    rng = np.random.default_rng(0)
    T = {s: telem(s) for s in range(len(A.runs))}
    res = {"held_nodes_masked": int(held.sum()), "radii_graph_ticks": list(RADII), "near_u": NEAR, "far_u": FAR, "goals": {}}
    allrows = []
    for name in names:
        g = json.load(open(f"/home/yezus/agent/runs/s5/goals/{slugs[name]}.json"))
        for k, e in enumerate(g["exemplars"]):
            s = A.where.get(str((Path("/home/yezus/agent") / e["run"] / "store").resolve()))
            if s is None or T[s] is None:
                continue
            run, D = A.runs[s], T[s]
            tk = np.asarray(run.v["tick"][:run.R, int(e["body"])])
            row = np.flatnonzero(tk == int(e["tick"]))
            if not len(row) or int(e["tick"]) >= D["T"]:
                continue
            node = rec.goal({"store": str(run.root), "row": int(row[0]), "body": int(e["body"])})
            if node is None:
                continue
            lv, pos = int(D["level"][e["tick"], e["body"]]), D["pos"][e["tick"], e["body"]][[0, 2]]
            d, _ = rec.route(node)
            q = []
            for si in range(len(A.runs)):
                Ds = T[si]
                if Ds is None:
                    continue
                rs = A.runs[si]
                for b in A.bodies["held"][si]:
                    tks = np.asarray(rs.v["tick"][:rs.R:5, b])
                    rows = np.arange(0, rs.R, 5)[:len(tks)]
                    ok = (tks >= 0) & (tks < Ds["T"])
                    rows, tks = rows[ok], tks[ok]
                    ok = Ds["ok"][tks, b] & (Ds["level"][tks, b] == lv) & ~rs.scene[rows, b]
                    for r, t in zip(rows[ok], tks[ok]):
                        q.append((si, int(r), int(b), float(np.hypot(*(Ds["pos"][t, b][[0, 2]] - pos)))))
            q = np.array(q, dtype=np.float64)
            if not len(q):
                continue
            near, far = np.flatnonzero(q[:, 3] <= NEAR), np.flatnonzero(q[:, 3] > NEAR)
            pick = np.r_[near[rng.permutation(len(near))[:PER]], far[rng.permutation(len(far))[:PER]]]
            q = q[pick]
            tok = torch.as_tensor(np.stack([np.asarray(A.runs[int(si)].v["tok"][int(r), int(b)]) for si, r, b, _ in q]))
            sims, nb = [], []
            for a in range(0, len(tok), 2048):
                v, i = rec.locate(rec.feats(tok[a:a + 2048].to(DEV)))
                sims.append(v)
                nb.append(i)
            sims, nb = np.concatenate(sims), np.concatenate(nb)
            tot = np.full(len(q), INF, np.int64)
            for j in range(len(q)):
                c = [nb[j, c] for c in range(nb.shape[1]) if sims[j, c] >= rec.tie and d[nb[j, c]] < INF]
                if c:
                    tot[j] = int(d[c[0]] // 2)
            wn, wf = len(near) / max(min(len(near), PER), 1), len(far) / max(min(len(far), PER), 1)
            for j in range(len(q)):
                allrows.append((name, k, int(q[j, 0]) * 1000 + int(q[j, 2]), q[j, 3], tot[j], wn if q[j, 3] <= NEAR else wf))
            print(name, k, "near", len(near), "far", len(far), "scored", len(q), round(time.time() - t0, 1), flush=True)
    a = np.array([(r[2], r[3], r[4], r[5]) for r in allrows], dtype=np.float64)
    gname = np.array([r[0] for r in allrows])
    for R in RADII:
        arr = a[:, 2] <= R
        nearm, farm = a[:, 1] <= NEAR, a[:, 1] > FAR
        w = a[:, 3]
        out = {"precision_base_rate": round(float((w * (arr & nearm)).sum() / max((w * arr).sum(), 1e-9)), 3), "arrived": int(arr.sum()), "precision_strict": round(float((arr & nearm).sum() / max(arr.sum(), 1)), 3), "false_far_share": round(float((arr & farm).sum() / max(arr.sum(), 1)), 3),
               "recall": round(float((arr & nearm).sum() / max(nearm.sum(), 1)), 3), "precision_ci90": boot(nearm[arr].astype(float), a[arr, 0], rng), "recall_ci90": boot(arr[nearm].astype(float), a[nearm, 0], rng)}
        out["per_goal"] = {n: {"arrived": int((arr & (gname == n)).sum()), "precision": round(float((arr & nearm & (gname == n)).sum() / max((arr & (gname == n)).sum(), 1)), 3),
                               "recall": round(float((arr & nearm & (gname == n)).sum() / max((nearm & (gname == n)).sum(), 1)), 3)} for n in names}
        res["goals"][f"R{R}"] = out
        print(R, {k: v for k, v in out.items() if k != "per_goal"}, flush=True)
    res["note2"] = "precision_base_rate re-weights each exemplar's near and far samples to their counts among all same-level held-out ticks (every 5th row)"
    res["note"] = "precision is measured on a 1:1 sample of near (<= 300 u, same level) and other same-level held-out ticks per exemplar; the live base rate of being near a goal is lower, so live precision is lower than this when recall is high"
    (OUT / "arrival.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
