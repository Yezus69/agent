import json, sys, time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, "C:/Users/Asav/source/repos/agent")
sys.path.insert(0, "C:/Users/Asav/source/repos/agent/runs/d1")
from couch.agent.s2 import S2
from couch.agent.label import sheet
from navaudit import ROOT, POST, BRIEF, SCHEMA, ground_dir, yaw, ang

PROMPT = ("You are System 2 of an agent playing Super Mario 64 through a controller. The game brief:\n" + BRIEF[:3000] +
          "\n\nIMAGE 1 is your MEMORY: {k} numbered frames, in time order, from an earlier visit in which Mario went from where he lands in Bob-omb Battlefield "
          "to the Chain Chomp's plateau (the last frames show the Chain Chomp or its post). IMAGE 2 is the CURRENT frame (640x480) of a new visit. "
          "Use the memory to recognise where Mario is now along or beside that route, then decide where he should head NEXT to reach the Chain Chomp's plateau. "
          "If a walkable place that leads there is visible in the current frame, give its pixel as point [x, y] in IMAGE 2 coordinates and turn = none; "
          "if the way is not visible, point = null and turn = left, right or around. Say in a few words where Mario is.")


def route(name, k=12):
    tr = np.load(ROOT / "eval_trace" / name)
    e = np.load(ROOT / "episodes" / name)
    c = tr["level"] == 9
    P = np.stack([tr["x"], tr["y"], tr["z"]], 1)
    d = np.linalg.norm((P - POST)[:, [0, 2]], axis=1)
    d[~c] = 1e9
    hit = int(np.argmin(d))
    t0 = int(np.argmax(c)) + 40
    ticks = e["tick"]
    idx = [int(np.argmin(np.abs(ticks - t))) for t in np.linspace(t0, hit, k)]
    return [cv2.imdecode(np.frombuffer(bytes(e["jpg"][e["off"][j]:e["off"][j + 1]]), np.uint8), 1)[..., ::-1] for j in idx]


def main(out):
    base = json.loads(Path("C:/Users/Asav/source/repos/agent/runs/d1/navaudit_chomp.json").read_text())
    good = []
    for ep in sorted((ROOT / "eval_trace").glob("*.npz")):
        tr = np.load(ep)
        c = tr["level"] == 9
        if c.any():
            P = np.stack([tr["x"], tr["y"], tr["z"]], 1)
            d = np.linalg.norm((P - POST)[:, [0, 2]], axis=1)
            d[~c] = 1e9
            if d.min() < 400 and np.argmin(d) - np.argmax(c) < 2500:
                good.append(ep.name)
    rng = np.random.default_rng(3)
    s2 = S2(log=str(Path(out).with_suffix(".s2.jsonl")))
    tmp = Path(s2.dir)
    futs, meta = [], []
    for r in base:
        mem = [g for g in good if g[:3] != r["ep"][:3] or g != r["ep"]]
        mem = [g for g in mem if g != r["ep"]]
        m = mem[rng.integers(len(mem))]
        sh = tmp / f"mem_{m}.png"
        if not sh.exists():
            sheet(route(m), cols=4).save(sh)
        e = np.load(ROOT / "episodes" / r["ep"])
        k = int(np.argmin(np.abs(e["tick"] - r["t"])))
        img = cv2.imdecode(np.frombuffer(bytes(e["jpg"][e["off"][k]:e["off"][k + 1]]), np.uint8), 1)[..., ::-1]
        while sum(not f.done() for f in futs) >= 10:
            time.sleep(0.2)
        futs.append(s2.ask(PROMPT.format(k=12), [sh, img], schema=SCHEMA, key=f"{r['ep']}:{r['t']}:{m}"))
        meta.append((r, m))
    rows = []
    for (r, m), f in zip(meta, futs):
        a = f.result(300)
        tr = np.load(ROOT / "eval_trace" / r["ep"])
        t = r["t"]
        P = np.stack([tr["x"], tr["y"], tr["z"]], 1).astype(float)
        cam, foc = tr["cam"][t].astype(float), tr["focus"][t].astype(float)
        row = {"ep": r["ep"], "t": t, "memory": m, "answer": a, "ref": r["ref"], "cam_err": r["cam_err"], "s2_single": r.get("s2_err")}
        if a and a.get("point") and len(a["point"]) == 2:
            q = ground_dir(np.array(a["point"], float) / 2, cam, foc, P[t][1])
            row["s2_err"] = float(ang(yaw(q - P[t]), r["ref"]))
        elif a and a.get("turn") in ("left", "right", "around"):
            row["s2_err"] = float(ang(yaw(foc - cam) + {"left": np.pi / 2, "right": -np.pi / 2, "around": np.pi}[a["turn"]], r["ref"]))
        rows.append(row)
    Path(out).write_text(json.dumps(rows))
    ok = [x for x in rows if "s2_err" in x]
    for key in ("s2_err", "s2_single", "cam_err"):
        v = np.array([x[key] for x in ok if x.get(key) is not None])
        print(key, "n", len(v), "within45", round(float((v < np.pi / 4).mean()), 3), "within90", round(float((v < np.pi / 2).mean()), 3), "median_deg", round(float(np.degrees(np.median(v))), 1))
    print(s2.stats())
    s2.close()


if __name__ == "__main__":
    main(sys.argv[1])
