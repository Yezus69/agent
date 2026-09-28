import json
import os
import sys
from pathlib import Path

import numpy as np

K = np.array([1636.0, 4242.0, -5567.0])


def project(cam, foc, P, W=320, H=240, fov=45):
    f = foc - cam
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 1, 0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    fl = (H / 2) / np.tan(np.radians(fov / 2))
    d = P - cam
    z = d @ f
    return (W / 2 + fl * (d @ r) / z, H / 2 - fl * (d @ u) / z) if z > 0 else (np.nan, np.nan)


if __name__ == "__main__":
    D = Path("runs/s3/mountain")
    R = [json.loads(l) for l in open(D / "labels.jsonl")]
    rows = []
    for r in R:
        p = r["src"].replace("/episodes/", "/eval_trace/")
        if not os.path.exists(p):
            continue
        t = np.load(p)
        k = min(r["tick"], len(t["x"]) - 1)
        if t["level"][k] != 9:
            continue
        u, v = project(t["cam"][k].astype(float), t["focus"][k].astype(float), K)
        rows.append({"name": r["name"], "state": r["state"], "u": None if np.isnan(u) else round(float(u)), "v": None if np.isnan(v) else round(float(v)), "summit_in_frame": bool(0 <= u < 320 and 0 <= v < 240), "summit_in_columns": bool(0 <= u < 320)})
    out = {"bob_frames_with_trace": len(rows), "summit_in_frame": sum(x["summit_in_frame"] for x in rows), "summit_in_columns": sum(x["summit_in_columns"] for x in rows)}
    for key in ("summit_in_frame", "summit_in_columns"):
        sel = [x for x in rows if x[key]]
        out[key + "_states"] = {s: sum(x["state"] == s for x in sel) for s in ("pos", "mountain_no_foot", "rejected", "neg", "unchecked", "fail")}
    out["summit_v_when_in_columns_10_50_90"] = np.percentile([x["v"] for x in rows if x["summit_in_columns"]], [10, 50, 90]).round().tolist() if out["summit_in_columns"] else None
    json.dump(out | {"rows": rows}, open(D / "summit_in_view.json", "w"))
    print(json.dumps(out))
