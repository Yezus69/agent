import json, sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, "C:/Users/Asav/source/repos/agent")
sys.path.insert(0, "C:/Users/Asav/AppData/Local/Temp/claude/C--Users-Asav-source-repos-agent/504c0e39-59ad-4414-b872-43a1f3570a95/scratchpad")
from couch.agent.s2 import S2
from trackeval import W, H, FY

ROOT = Path("C:/Users/Asav/source/repos/agent/runs/s1/ev/r5a")
POST = np.array([260.0, 735.0, 1920.0])
BRIEF = Path("C:/Users/Asav/source/repos/agent/couch/configs/sm64.yaml").read_text().split("brief: |", 1)[1]

PROMPT = ("You are System 2 of an agent playing Super Mario 64 through a controller. The game brief:\n" + BRIEF[:4200] +
          "\n\nThis frame is from Bob-omb Battlefield (640x480). Mario's goal right now: reach {goal}. Decide where Mario should head NEXT. "
          "If a walkable place that leads toward the goal is visible, give its pixel as point [x, y] (on the ground or path, not on the sky or a wall) and turn = none. "
          "If the way toward the goal is not visible in this view, give point = null and turn = left, right or around. Also say in a few words where Mario is.")
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["where", "point", "turn", "confidence"],
          "properties": {"where": {"type": "string"}, "point": {"type": ["array", "null"], "items": {"type": "number"}}, "turn": {"type": "string", "enum": ["none", "left", "right", "around"]}, "confidence": {"type": "number"}}}


def basis(cam, focus):
    f = focus - cam
    f /= np.linalg.norm(f)
    r = np.cross(f, [0.0, 1.0, 0.0])
    r /= np.linalg.norm(r)
    return f, r, np.cross(r, f)


def ground_dir(px, cam, focus, y):
    f, r, u = basis(cam, focus)
    ray = f + r * (px[0] - W / 2) / FY - u * (px[1] - H / 2) / FY
    if ray[1] < -1e-3:
        t = (y - cam[1]) / ray[1]
        q = cam + t * ray
    else:
        q = cam + 5000 * ray
    return q


def yaw(v):
    return np.arctan2(v[0], v[2])


def ang(a, b):
    return abs((a - b + np.pi) % (2 * np.pi) - np.pi)


def main(out, n=160, seed=0):
    rng = np.random.default_rng(seed)
    tracks, frames = [], []
    for ep in sorted((ROOT / "eval_trace").glob("*.npz")):
        tr = np.load(ep)
        c = tr["level"] == 9
        if not c.any():
            continue
        P = np.stack([tr["x"], tr["y"], tr["z"]], 1).astype(float)
        d = np.linalg.norm((P - POST)[:, [0, 2]], axis=1)
        d[~c] = 1e9
        hit = int(np.argmin(d)) if d.min() < 600 else -1
        tracks.append((ep.name, P, c, hit, tr["cam"].astype(float), tr["focus"].astype(float)))
    ref_pts, ref_dir = [], []
    for name, P, c, hit, _, _ in tracks:
        if hit < 0:
            continue
        s = int(np.argmax(c)) + 60
        for t in range(s, hit - 30, 5):
            v = P[t + 30] - P[t]
            if np.hypot(v[0], v[2]) > 150 and c[t:t + 31].all():
                ref_pts.append(P[t])
                ref_dir.append(yaw(v))
    ref_pts, ref_dir = np.array(ref_pts), np.array(ref_dir)
    for name, P, c, hit, cam, foc in tracks:
        e = np.load(ROOT / "episodes" / name)
        ticks = e["tick"]
        for k in np.flatnonzero(c[np.clip(ticks, 0, len(c) - 1)]):
            t = int(ticks[k])
            if t < np.argmax(c) + 60 or t + 30 >= len(c) or not c[t:t + 31].all():
                continue
            dd = np.linalg.norm((ref_pts - P[t])[:, [0, 2]], axis=1)
            near = dd < 400
            if near.sum() < 5 or np.hypot(*(P[t] - POST)[[0, 2]]) < 800:
                continue
            m = np.arctan2(np.sin(ref_dir[near]).mean(), np.cos(ref_dir[near]).mean())
            conc = np.hypot(np.sin(ref_dir[near]).mean(), np.cos(ref_dir[near]).mean())
            if conc < 0.7:
                continue
            frames.append((name, k, t, m, conc))
    pick = [frames[i] for i in rng.choice(len(frames), min(n, len(frames)), replace=False)]
    s2 = S2(log=str(Path(out).with_suffix(".s2.jsonl")))
    futs, live = [], []
    for name, k, t, m, conc in pick:
        while sum(not x.done() for x in live) >= 12:
            import time; time.sleep(0.2)
        e = np.load(ROOT / "episodes" / name)
        img = cv2.imdecode(np.frombuffer(bytes(e["jpg"][e["off"][k]:e["off"][k + 1]]), np.uint8), 1)[..., ::-1]
        live.append(s2.ask(PROMPT.format(goal="the Chain Chomp's plateau: the Chain Chomp, the huge black ball with teeth chained to a wooden post"), [img], schema=SCHEMA, key=f"{name}:{t}"))
        futs.append(live[-1])
    rows = []
    for (name, k, t, m, conc), f in zip(pick, futs):
        try:
            a = f.result(180)
        except Exception:
            a = None
        tr = next(x for x in tracks if x[0] == name)
        P, cam, foc = tr[1], tr[4], tr[5]
        fw = foc[t] - cam[t]
        motion = P[t + 30] - P[t]
        row = {"ep": name, "t": t, "ref": float(m), "conc": float(conc), "answer": a, "cam_err": float(ang(yaw(fw), m)), "policy_err": float(ang(yaw(motion), m)) if np.hypot(motion[0], motion[2]) > 50 else None}
        if a and a.get("point") and len(a["point"]) == 2:
            q = ground_dir(np.array(a["point"], float) / 2, cam[t], foc[t], P[t][1])
            row["s2_err"] = float(ang(yaw(q - P[t]), m))
        elif a and a.get("turn") in ("left", "right", "around"):
            base = yaw(fw)
            row["s2_err"] = float(ang(base + {"left": np.pi / 2, "right": -np.pi / 2, "around": np.pi}[a["turn"]], m))
        rows.append(row)
    Path(out).write_text(json.dumps(rows))
    ok = [r for r in rows if "s2_err" in r]
    for key in ("s2_err", "cam_err", "policy_err"):
        v = np.array([r[key] for r in ok if r.get(key) is not None])
        print(key, "n", len(v), "within45", round(float((v < np.pi / 4).mean()), 3), "within90", round(float((v < np.pi / 2).mean()), 3), "median_deg", round(float(np.degrees(np.median(v))), 1))
    pts = [r for r in ok if r["answer"].get("point")]
    rng2 = np.random.default_rng(1)
    perm = rng2.permutation(len(pts))
    sh = []
    for r, j in zip(pts, perm):
        o = pts[j]
        tr = next(x for x in tracks if x[0] == r["ep"])
        q = ground_dir(np.array(o["answer"]["point"], float) / 2, tr[4][r["t"]], tr[5][r["t"]], tr[1][r["t"]][1])
        sh.append(ang(yaw(q - tr[1][r["t"]]), r["ref"]))
    sh = np.array(sh)
    print("s2_shuffled_points n", len(sh), "within45", round(float((sh < np.pi / 4).mean()), 3), "median_deg", round(float(np.degrees(np.median(sh))), 1))
    print(s2.stats())
    s2.close()


if __name__ == "__main__":
    main(sys.argv[1])
