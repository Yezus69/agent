import argparse
import glob
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, "/home/yezus/agent/runs/rl/build")
from eval_score import stages

STAKE, GP, HZ, HOUR = np.array([260.0, 1920.0]), 0x0080023C, 10, 36000
COLS = ("body_h", "entries", "course", "plank", "cross", "upper15", "zone", "zone_t", "post", "post_t", "top_t", "pounds", "release3", "stars", "deaths")


def spans(m, gap=0):
    out = []
    for s, e in stages.spans(m):
        if out and s - out[-1][1] <= gap:
            out[-1] = (out[-1][0], e)
        else:
            out.append((s, e))
    return out


def arms(run, n):
    p = Path(run) / "arms.json"
    if not p.exists():
        return {"all": list(range(n))}
    return {k: [int(b) for b in v if int(b) < n] for k, v in json.load(open(p))["envs"].items()} | {"all": list(range(n))}


def score(run):
    run = Path(run)
    t = stages.telem(run / "telem")
    T, n = t["level"].shape
    row0 = int(t["row"][0])
    se = stages.from_telem(t, HZ, source=run.name, starts=stages.new_games(run, n, T, row0))
    lv, pos, act = t["level"], t["pos"], t["action"].astype(np.int64)
    y, d = pos[..., 1], np.hypot(pos[..., 0] - STAKE[0], pos[..., 2] - STAKE[1])
    bob = lv == 9
    up = bob & (y > 650)
    m = {"known": lv >= 0, "bob": bob, "zone_t": up & (d < 900), "post_t": up & (d < 300), "top_t": bob & (d < 100) & (y > 940)}
    gp = bob & (act == GP) & (d < 150) & (y > 800)
    land = gp & ~np.vstack([np.zeros((1, n), bool), gp[:-1]])
    ev = [{"kind": {"bridge": "plank", "entry": "entries", "death": "deaths", "star": "stars"}[e["stage"]], "body": e["body"], "t0": e["t0"], "t1": e["t1"], "crossed": e.get("kind") == "crossed"}
          for e in se.events if e["stage"] in ("bridge", "entry", "death", "star")]
    ev += [{"kind": "cross", "body": e["body"], "t0": e["t0"], "t1": e["t1"]} for e in ev if e["kind"] == "plank" and e["crossed"]]
    for b in range(n):
        ev += [{"kind": "upper15", "body": b, "t0": s, "t1": e} for s, e in spans(up[:, b]) if e - s + 1 >= 15 * HZ]
        for k, name in (("zone_t", "zone"), ("post_t", "post")):
            ev += [{"kind": name, "body": b, "t0": s, "t1": e, "ticks": int(m[k][s:e + 1, b].sum()), "closest": int(s + np.argmin(np.where(m[k][s:e + 1, b], d[s:e + 1, b], np.inf))),
                    "min_d": float(d[s:e + 1, b][m[k][s:e + 1, b]].min())} for s, e in spans(m[k][:, b], 3 * HZ)]
        ev += [{"kind": "pounds", "body": b, "t0": int(k), "t1": int(k)} for k in np.flatnonzero(land[:, b])]
        for s, e in spans(bob[:, b]):
            if land[s:e + 1, b].sum() >= 3:
                ev.append({"kind": "release3", "body": b, "t0": s, "t1": e})
    return t, m, ev, n, row0


def table(m, ev, bodies, row0, hours):
    w = int(round(hours * HOUR))
    T = m["known"].shape[0]
    nb = (row0 + T - 1) // w + 1
    rows = np.zeros((nb, len(COLS)))
    for b in bodies:
        for k in ("known", "bob", "zone_t", "post_t", "top_t"):
            c = np.bincount((row0 + np.flatnonzero(m[k][:, b])) // w, minlength=nb)
            if k == "known":
                rows[:, 0] += c / HOUR
            elif k == "bob":
                rows[:, 2] += c
            else:
                rows[:, COLS.index(k)] += c
    bs = set(bodies)
    for e in ev:
        if e["body"] in bs and e["kind"] in COLS:
            rows[(row0 + e["t0"]) // w, COLS.index(e["kind"])] += 1
    tot = rows.sum(0)
    for r in (*rows, tot):
        r[2] = r[2] / max(r[0] * HOUR, 1)
    return rows, tot


def fmt(name, rows, tot, hours):
    head = f"{'':>9}" + "".join(f"{c:>9}" for c in COLS)
    out = [f"arm {name}", head]
    lab = [f"{(k * hours):>5.1f}h" for k in range(len(rows))]
    for l, r in [*zip(lab, rows), ("total", tot)]:
        if r[0] <= 0:
            continue
        out.append(f"{l:>9}" + "".join(f"{x:>9.2f}" if c in ("body_h", "course") else f"{int(round(x)):>9d}" for c, x in zip(COLS, r)))
    out.append(f"{'':>9} crossing {tot[4] / max(tot[3], 1):.1%} of plank attempts; per body-hour: entries {tot[1] / max(tot[0], 1e-9):.2f}, upper15 {tot[5] / max(tot[0], 1e-9):.2f}, "
               f"zone {tot[6] / max(tot[0], 1e-9):.3f}, post {tot[8] / max(tot[0], 1e-9):.3f}")
    return "\n".join(out)


class Frames:
    def __init__(self, run, b):
        self.files = []
        for f in sorted(glob.glob(f"{run}/episodes/e{b:02d}_*.npz")):
            z = np.load(f)
            self.files.append((f, z["tick"], z["film_tick"] if "film_tick" in z.files else np.zeros(0, np.int32)))

    def get(self, t0, t1, film):
        out = []
        for f, tk, ft in self.files:
            k = ft if film else tk
            if not len(k) or k[-1] < t0 or k[0] > t1:
                continue
            z = np.load(f)
            off, buf = (z["film_off"], z["film_jpg"]) if film else (z["off"], z["jpg"])
            out += [(int(k[j]), buf[off[j]:off[j + 1]].tobytes()) for j in np.flatnonzero((k >= t0) & (k <= t1))]
        return sorted(out)


def tile(fr, t, b, row0, size, cols, n):
    fr = fr[::max(1, -(-len(fr) // n))][:n]
    ims = []
    for k, jpg in fr:
        im = cv2.resize(cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR), size)
        r = k - row0
        if 0 <= r < len(t["level"]):
            p = t["pos"][r, b]
            dd = np.hypot(p[0] - STAKE[0], p[2] - STAKE[1])
            lab = f"{k / HZ:.1f}s L{t['level'][r, b]} y{p[1]:.0f} d{dd:.0f} {t['action'][r, b]:08x}" if size[0] >= 200 else f"{k / HZ:.0f}s y{p[1]:.0f} d{dd:.0f}"
            if "has" in t and t["has"][r, b]:
                g = t["goal"][r, b]
                cv2.circle(im, (int(g[0] * size[0] / 320), int(g[1] * size[1] / 240)), max(3, size[0] // 40), (0, 0, 255), 1)
        else:
            lab = f"{k / HZ:.1f}s"
        cv2.rectangle(im, (0, 0), (size[0], 11), (0, 0, 0), -1)
        cv2.putText(im, lab, (2, 9), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        ims.append(im)
    if not ims:
        return None
    while len(ims) % cols:
        ims.append(np.zeros_like(ims[0]))
    return np.vstack([np.hstack(ims[r:r + cols]) for r in range(0, len(ims), cols)])


def sheets(run, t, ev, row0):
    out = Path(run) / "sheets"
    out.mkdir(exist_ok=True)
    cache, made, missing = {}, [], 0
    for e in ev:
        if e["kind"] not in ("post", "stars"):
            continue
        b = e["body"]
        fr = cache.setdefault(b, Frames(run, b))
        c = row0 + e.get("closest", e["t0"])
        lo, hi = (row0 + e["t0"] - 10 * HZ, row0 + e["t1"] + 10 * HZ) if e["kind"] == "post" else (c - 25 * HZ, c + 5 * HZ)
        parts = [tile(fr.get(lo, hi, False), t, b, row0, (120, 90), 12, 24), tile(fr.get(c - 14, c + 15, True), t, b, row0, (240, 180), 6, 30)]
        parts = [p for p in parts if p is not None]
        if not parts:
            missing += 1
            continue
        path = out / f"{'post' if e['kind'] == 'post' else 'star'}_b{b:02d}_t{row0 + e['t0']:08d}.jpg"
        cv2.imwrite(str(path), np.vstack(parts), [cv2.IMWRITE_JPEG_QUALITY, 80])
        e["sheet"] = str(path)
        made.append(path)
    return made, missing


def funnel(run, hours=1.0, draw=True):
    t, m, ev, n, row0 = score(run)
    res = {"run": str(run), "bodies": n, "ticks": int(m["known"].shape[0]), "row0": row0, "hours": hours, "arms": {}}
    text = []
    for name, bodies in arms(run, n).items():
        rows, tot = table(m, ev, bodies, row0, hours)
        res["arms"][name] = {"bodies": bodies, "total": dict(zip(COLS, tot.tolist())), "rows": [dict(zip(COLS, r.tolist())) for r in rows]}
        text.append(fmt(name, rows, tot, hours))
    if draw:
        made, missing = sheets(run, t, ev, row0)
        res["sheets"], res["sheets_missing"] = [str(p) for p in made], missing
        text.append(f"sheets: {len(made)} written to {Path(run) / 'sheets'}, {missing} events without frames")
    text.append("release3 = a course visit with >= 3 stake pounds (a proxy: the Chomp's state is not in telemetry); zone and post are on the upper field (y > 650)")
    res["events"] = [e for e in ev if e["kind"] in ("post", "stars", "release3", "pounds")]
    json.dump(res, open(Path(run) / "funnel.json", "w"), indent=1, default=int)
    return res, "\n\n".join(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--hours", type=float, default=1.0)
    a = ap.parse_args()
    print(funnel(a.run, a.hours)[1])


if __name__ == "__main__":
    main()
