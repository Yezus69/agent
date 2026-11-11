import json
import sys
from pathlib import Path

import numpy as np

# how far bodies get past the castle door (telemetry, evaluation only): inside, the Bob-omb room, a course, a star
for root in sys.argv[1:]:
    rows = []
    for d in sorted(Path(root).glob("s*")):
        out = [json.loads(l) for l in open(d / "out.txt") if l.startswith("{")]
        lv = {r["first_time_in_level"]: r["tick"] for r in out if "first_time_in_level" in r}
        log = [json.loads(l) for l in open(d / "log.jsonl")] if (d / "log.jsonl").exists() else []
        te = np.load(d / "telem.npy") if (d / "telem.npy").exists() else np.zeros((0, 8))
        room = te[(te[:, 1] == 6) & (te[:, 3] < -3200) & (te[:, 4] > 100) & (te[:, 4] < 400) & (te[:, 5] > -1700) & (te[:, 5] < 900)]
        rows.append({"ticks": max([r.get("tick", 0) for r in out] or [0]), "in": lv.get(6), "room": int(room[0, 0]) if len(room) else None, "room_ticks": len(room), "course": min([t for k, t in lv.items() if k not in (16, 6, 26)] or [None], key=lambda x: x or 1e9),
                     "levels": sorted(lv), "stars": int(te[:, 7].max()) if len(te) else 0, "places": sum(bool(r.get("fresh")) and not r.get("died") for r in log), "inside": float((te[:, 1] != 16).mean()) if len(te) else 0.0,
                     "buttons": sum("try" in r and "blamed" not in r and "scene" not in r for r in log), "deaths": sum(r.get("event") == "life" and r["n"] < 0 for r in log), "coins": sum(r["n"] for r in log if r.get("event") == "coin")})
    mins = lambda k: [round(r[k] / 600, 1) for r in sorted((r for r in rows if r[k] is not None), key=lambda r: r[k])]
    print(root, "n", len(rows), "| ticks", min(r["ticks"] for r in rows), "| inside the castle", len(mins("in")), mins("in"), "| Bob-omb room", len(mins("room")), mins("room"), "| a course", len(mins("course")), mins("course"),
          "| stars", sum(r["stars"] for r in rows), "| places a body", round(float(np.mean([r["places"] for r in rows])), 1), "| share of play past the door", round(float(np.mean([r["inside"] for r in rows])), 2),
          "| buttons at things", sum(r["buttons"] for r in rows), "| coins", sum(r["coins"] for r in rows), "| deaths", sum(r["deaths"] for r in rows), "| levels", sorted({k for r in rows for k in r["levels"]}))
