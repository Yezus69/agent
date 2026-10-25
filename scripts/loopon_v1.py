import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_goals as eg
from couch.agent.ledger import label
from couch.agent.play import frame_at

CASTLE = (6, 16, 26)
WEDGE = np.array([8.0, 1.5, 1.5, 3.5, 3.5, 5.5, 5.5, 7.0, 8.0])
OUT = Path("/home/yezus/agent/runs/s5/loopon/v1")


def truth(D, b):
    lv, alive, st = D["level"][:, b], D["alive"][:, b], D["stars"][:, b]
    dead = list(np.flatnonzero(D["dead0"][:, b]))
    for t in np.flatnonzero((lv[1:] == 6) & ~np.isin(lv[:-1], CASTLE) & (lv[:-1] >= 0)) + 1:
        if not any(t - 300 <= d <= t for d in dead) and st[min(t + 50, len(st) - 1)] == st[max(t - 50, 0)] and (D["action"][max(t - 3, 0), b] & 0x800):
            dead.append(int(t))
    w = WEDGE[np.clip(D["health"][:, b].astype(np.int64) >> 8, 0, 8)]
    drop = np.flatnonzero((np.diff(w) < 0) & alive[1:] & alive[:-1] & (w[1:] > 0)) + 1
    band = [int(t) for i, t in enumerate(drop) if i == 0 or t - drop[i - 1] > 20]
    return sorted(dead), band


def pair(a, b, lo, hi):
    used, lags = set(), []
    for t in a:
        c = [j for j, u in enumerate(b) if j not in used and lo <= t - u <= hi]
        if c:
            j = min(c, key=lambda j: abs(t - b[j]))
            used.add(j)
            lags.append(int(t - b[j]))
    return len(lags), lags


def audit(job):
    run, g = job
    store = Path(run) / "store"
    r, src, evs, led = label(store, **g)
    D = eg.telemetry(run)
    n = json.load(open(store / "meta.json"))["n"]
    tick = np.fromfile(store / "tick.bin", np.int64)[:len(r) * n].reshape(-1, n)
    res = {"lives_drop": [0, 0, 0, 0], "band_drop": [0, 0, 0, 0], "lags_lives": [], "lags_band": [], "lives_up": 0, "stars": 0, "coin_up": 0, "coin_down": 0, "masked": 0, "fatal_or_masked_band": 0,
           "body_hours": 0.0, "has_band": bool((Path(store) / "hud.bin").exists() and (np.fromfile(store / "hud.bin", np.int16)[::4] >= 0).any())}
    coins, lives_up, stars, fp = [], [], [], []
    for b in range(n):
        tk = tick[:, b]
        ok = (tk >= 0) & (tk < D["T"])
        res["body_hours"] += ok.sum() / 36000
        Db = {key: D[key] for key in ("level", "alive", "stars", "dead0", "health", "action")}
        dead, band = truth(Db, b)
        dead = [t for t in dead if tk[ok].min() <= t <= tk[ok].max()] if ok.any() else []
        band = [t for t in band if tk[ok].min() <= t <= tk[ok].max()] if ok.any() else [] if res["has_band"] else []
        mine = [e for e in evs if e["body"] == b]
        ld = [int(tk[e["tick"]]) for e in mine if e["field"] == "lives" and e["new"] < e["old"]]
        bd = [int(tk[e["tick"]]) for e in mine if e["field"] == "band"]
        for key, ev, tr, lo, hi in (("lives_drop", ld, dead, -30, 300), ("band_drop", bd if res["has_band"] else [], band if res["has_band"] else [], -15, 40)):
            m, lags = pair(ev, tr, lo, hi)
            m2, _ = pair(tr, ev, -hi, -lo)
            res[key] = [res[key][0] + len(ev), res[key][1] + m, res[key][2] + len(tr), res[key][3] + m2]
            res["lags_" + key.split("_")[0]] += lags
            if key == "lives_drop":
                fp += [(b, t) for t in ev if not any(-30 <= t - u <= 300 for u in tr)]
        for e in mine:
            t = int(tk[e["tick"]])
            res["masked"] += e["src"] == 128
            if e["field"] == "coins":
                res["coin_up" if e["new"] > e["old"] else "coin_down"] += 1
                coins.append((b, t, e["old"], e["new"], e["r"]))
            elif e["field"] == "lives" and e["new"] > e["old"]:
                res["lives_up"] += 1
                lives_up.append((b, t, e["old"], e["new"], e["r"]))
            elif e["field"] == "stars":
                res["stars"] += 1
                stars.append((b, t, e["old"], e["new"], e["r"]))
    return run, g, res, coins, lives_up, stars, fp, led.state()["params"]


def tile(img, text):
    img = np.zeros((240, 320, 3), np.uint8) if img is None else cv2.resize(img, (320, 240))
    img = img.copy()
    cv2.rectangle(img, (0, 0), (320, 18), (0, 0, 0), -1)
    cv2.putText(img, text, (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    return img


def sheet(items, path, before=-15, after=15):
    rows = []
    for run, b, t, o, v, r in items:
        a, ta = frame_at(run, b, t + before, slack=6)
        c, tc = frame_at(run, b, t + after, slack=6)
        rows.append(np.concatenate([tile(a, f"{Path(run).parent.name}/{Path(run).name} b{b} t{ta}: {o}"), tile(c, f"t{tc}: {v}  r={r:+.2f}")], 1))
    cols = [np.concatenate(rows[j:j + 10], 0) for j in range(0, len(rows), 10)]
    h = max(c.shape[0] for c in cols)
    cols = [np.pad(c, ((0, h - c.shape[0]), (0, 8), (0, 0)), constant_values=255) for c in cols]
    cv2.imwrite(str(path), cv2.cvtColor(np.concatenate(cols, 1), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    runs = [r for r in json.loads(sys.argv[1])]
    grid = json.loads(sys.argv[2])
    jobs = [(r, g) for g in grid for r in runs]
    out = {}
    with ProcessPoolExecutor(min(32, len(jobs))) as ex:
        for run, g, res, coins, lives_up, stars, fp, params in ex.map(audit, jobs):
            out.setdefault("_".join(f"{a}{b}" for a, b in g.items()), {})[run] = {"res": res, "coins": coins, "lives_up": lives_up, "stars": stars, "fp": fp, "params": params}
            print(run, g, res["lives_drop"], res["band_drop"], "stars", res["stars"], "lives_up", res["lives_up"], "coins", res["coin_up"], res["coin_down"], flush=True)
    summary = {}
    for g, per in out.items():
        tot = {key: np.sum([v["res"][key] for v in per.values()], 0).tolist() for key in ("lives_drop", "band_drop")}
        s = {"per_store": {}, "stars": int(sum(v["res"]["stars"] for v in per.values())), "lives_up": int(sum(v["res"]["lives_up"] for v in per.values())),
             "coin_up": int(sum(v["res"]["coin_up"] for v in per.values())), "coin_down": int(sum(v["res"]["coin_down"] for v in per.values())), "body_hours": round(float(sum(v["res"]["body_hours"] for v in per.values())), 1)}
        for key, (e, m, t, m2) in tot.items():
            s[key] = {"ledger": e, "precision": round(m / e, 3) if e else None, "telemetry": t, "recall": round(m2 / t, 3) if t else None}
        ll = [x for v in per.values() for x in v["res"]["lags_lives"]]
        bl = [x for v in per.values() for x in v["res"]["lags_band"]]
        s["lives_lag_ticks"] = {"p5": float(np.percentile(ll, 5)), "p50": float(np.percentile(ll, 50)), "p95": float(np.percentile(ll, 95))} if ll else None
        s["band_lag_ticks"] = {"p5": float(np.percentile(bl, 5)), "p50": float(np.percentile(bl, 50)), "p95": float(np.percentile(bl, 95))} if bl else None
        for run, v in per.items():
            r = v["res"]
            s["per_store"][run] = {key: {"ledger": r[key][0], "precision": round(r[key][1] / r[key][0], 3) if r[key][0] else None, "telemetry": r[key][2], "recall": round(r[key][3] / r[key][2], 3) if r[key][2] else None}
                                   for key in ("lives_drop", "band_drop")} | {"stars": r["stars"], "lives_up": r["lives_up"], "coin_up": r["coin_up"], "coin_down": r["coin_down"], "body_hours": round(r["body_hours"], 2)}
        summary[g] = s
    (OUT / f"audit_{sys.argv[4] if len(sys.argv) > 4 else 0}.json").write_text(json.dumps(summary, indent=1))
    rng = np.random.default_rng(0)
    pick = sys.argv[3] if len(sys.argv) > 3 else next(iter(out))
    per = out[pick]
    coins = [(run, *c) for run, v in per.items() for c in v["coins"]]
    (OUT / f"events_{pick}.json").write_text(json.dumps(coins))
    if coins:
        sheet([coins[i] for i in sorted(rng.choice(len(coins), min(40, len(coins)), replace=False))], OUT / f"coins_{pick}.jpg")
    other = [(run, *c) for run, v in per.items() for c in v["lives_up"] + v["stars"]]
    if other:
        sheet([other[i] for i in sorted(rng.choice(len(other), min(20, len(other)), replace=False))], OUT / f"lives_up_stars_{pick}.jpg")
    fps = [(run, b, t, "?", "?", -0.5) for run, v in per.items() for b, t in v["fp"]]
    if fps:
        sheet([fps[i] for i in sorted(rng.choice(len(fps), min(20, len(fps)), replace=False))], OUT / f"lives_fp_{pick}.jpg", -60, 60)
    print(json.dumps({g: {k: v for k, v in s.items() if k != "per_store"} for g, s in summary.items()}, indent=1))


if __name__ == "__main__":
    main()
