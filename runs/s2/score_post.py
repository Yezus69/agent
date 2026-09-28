import glob, json, sys, numpy as np
POST = np.array([260, 768, 1920.0])
GPL, LEDGE, CLIMBS = 0x0080023C, 0x0800034B, (0x0000054C, 0x0000054D, 0x0000054E, 0x0000054F)


def episode(f):
    t = np.load(f); c = t["level"] == 9
    if c.sum() < 50: return {"course": False}
    d = np.hypot(t["x"] - POST[0], t["z"] - POST[2]); y = t["y"] - POST[1]; a = t["action"]
    land = np.flatnonzero((np.diff((a == GPL).astype(int)) == 1)) + 1
    on = [k for k in land if d[k] < 90 and y[k] > 100]
    heights = sorted(set(int(round((205 - y[k]) / 65)) for k in on))
    return {"course": True, "plateau": bool(((y > -60) & (d < 1500) & c).any()), "min_d": float(d[c].min()), "t300": int((c & (d < 300) & (y > -60)).sum()),
            "ledge": int(((np.diff((a == LEDGE).astype(int)) == 1) & (d[1:] < 150)).sum()), "ontop": int((c & (d < 80) & (y > 150)).sum()),
            "pounds_on_post": len(on), "sink_levels": heights, "released": bool(((a == 0x20001306) & (d < 250)).any()), "star_d": float(np.hypot(t["x"] - 1550, t["z"] - 300)[c].min()),
            "gp_near": int(sum(1 for k in land if d[k] < 300)), "deaths": int((np.diff(((t["flags"] & 2) != 0).astype(int)) == 1).sum()), "star": bool(t["stars"].max() > t["stars"][0])}


if __name__ == "__main__":
    for run in sys.argv[1:]:
        R = [episode(f) for f in sorted(glob.glob(f"{run}/eval_trace/*.npz"))]
        c = [r for r in R if r["course"]]
        s = {"run": run, "episodes": len(R), "course": len(c), "plateau": sum(r["plateau"] for r in c), "within300": sum(r["t300"] > 0 for r in c),
             "ledge_grabs": sum(r["ledge"] for r in c), "ontop_eps": sum(r["ontop"] > 0 for r in c), "pounds_on_post": sum(r["pounds_on_post"] for r in c),
             "eps_with_pound": sum(r["pounds_on_post"] > 0 for r in c), "released": sum(r["released"] for r in c), "star_within300": sum(r["star_d"] < 300 for r in c), "max_sink": max([max(r["sink_levels"]) + 1 for r in c if r["sink_levels"]] or [0]),
             "gp_near": sum(r["gp_near"] for r in c), "deaths": sum(r["deaths"] for r in c), "stars": sum(r["star"] for r in c)}
        print(json.dumps(s))
