import json, sys, time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, "C:/Users/Asav/source/repos/agent")
from couch.agent.s2 import S2
from couch.agent.director import ASK, SCHEMA

ROOT = Path("C:/Users/Asav/source/repos/agent/runs/s1/ev/r5a")
POST = np.array([260.0, 735.0, 1920.0])
W, H = 320, 240
FY = (H / 2) / np.tan(np.radians(22.5))
TASK = ("Star 'Behind Chain Chomp's Gate': ground-pound the wooden post that the Chain Chomp (huge black ball with teeth) is chained to, three times, "
        "until the post is driven into the ground and the Chain Chomp breaks free; then take the Power Star behind the gate.")


def proj(P, cam, foc):
    f = foc - cam; f = f / np.linalg.norm(f); r = np.cross(f, [0, 1.0, 0]); r = r / np.linalg.norm(r); u = np.cross(r, f); d = P - cam
    z = d @ f
    return np.array([W / 2 + FY * (d @ r) / z, H / 2 - FY * (d @ u) / z]), z


def segdist(p, a, b):
    t = np.clip(((p - a) @ (b - a)) / max((b - a) @ (b - a), 1e-6), 0, 1)
    return float(np.linalg.norm(p - (a + t * (b - a))))


def main(n=60):
    rng = np.random.default_rng(0)
    cands = []
    for ep in sorted((ROOT / "eval_trace").glob("*.npz")):
        tr = np.load(ep)
        e = np.load(ROOT / "episodes" / ep.name)
        for k, t in enumerate(e["tick"]):
            if t >= len(tr["x"]) or tr["level"][t] != 9:
                continue
            M = np.array([tr["x"][t], tr["y"][t], tr["z"][t]], float)
            if np.linalg.norm((M - POST)[[0, 2]]) > 1200:
                continue
            cam, foc = tr["cam"][t].astype(float), tr["focus"][t].astype(float)
            a, za = proj(POST, cam, foc)
            b, zb = proj(POST + [0, 120, 0], cam, foc)
            if za > 0 and 5 < a[0] < W - 5 and 45 < b[1] and a[1] < H - 5:
                cands.append((ep.name, k, t, a, b, float(np.linalg.norm((M - POST)[[0, 2]]))))
    pick = [cands[i] for i in rng.choice(len(cands), min(n, len(cands)), replace=False)]
    print("candidates", len(cands), "picked", len(pick), flush=True)
    s2 = S2(log="C:/Users/Asav/AppData/Local/Temp/claude/C--Users-Asav-source-repos-agent/504c0e39-59ad-4414-b872-43a1f3570a95/scratchpad/postpoint_s2.jsonl")
    futs = []
    for name, k, t, a, b, dist in pick:
        e = np.load(ROOT / "episodes" / name)
        img = cv2.imdecode(np.frombuffer(bytes(e["jpg"][e["off"][k]:e["off"][k + 1]]), np.uint8), 1)[..., ::-1]
        while sum(not f.done() for f in futs) >= 12:
            time.sleep(0.2)
        futs.append(s2.ask(ASK.format(task=TASK, notes="", w=640, h=480), [img], schema=SCHEMA))
    rows = []
    for (name, k, t, a, b, dist), f in zip(pick, futs):
        ans = f.result(180)
        pt = np.array(ans["point"], float) / 2 if ans and ans.get("point") else None
        rows.append({"ep": name, "t": int(t), "dist": dist, "post_base": a.round(1).tolist(), "post_top": b.round(1).tolist(), "answer": ans, "err": segdist(pt, a, b) if pt is not None else None})
    Path("C:/Users/Asav/AppData/Local/Temp/claude/C--Users-Asav-source-repos-agent/504c0e39-59ad-4414-b872-43a1f3570a95/scratchpad/postpoint.json").write_text(json.dumps(rows))
    errs = np.array([r["err"] for r in rows if r["err"] is not None])
    print("answered with a point", len(errs), "of", len(rows))
    print("within 10 px of the post segment", int((errs < 10).sum()), "within 20", int((errs < 20).sum()), "median err", round(float(np.median(errs)), 1))
    for lo, hi in ((0, 500), (500, 900), (900, 1300)):
        sel = [r for r in rows if lo <= r["dist"] < hi]
        e = [r["err"] for r in sel if r["err"] is not None]
        print(f"dist {lo}-{hi}: n {len(sel)} pointed {len(e)} within20 {sum(x < 20 for x in e)}")
    from collections import Counter
    print(Counter((r["answer"] or {}).get("verb") for r in rows), Counter(str((r["answer"] or {}).get("target"))[:30] for r in rows).most_common(8))
    print(s2.stats())
    s2.close()


if __name__ == "__main__":
    main()
