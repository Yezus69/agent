import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from l7_signs import GP_LAND, frozen_bodies, pounds
from ladder import POST
from landings import telemetry


def gp_near(D, r=300.0):
    lv, pos, act = D["level"], D["pos"], D["action"].astype(np.int64)
    dp = np.hypot(pos[..., 0] - POST[0], pos[..., 2] - POST[1])
    new = np.r_[np.ones((1, act.shape[1]), bool), act[:-1] != GP_LAND] & (act == GP_LAND) & (lv == 9)
    return int((new & (dp < r)).sum()), int(new.sum())


def stake_seconds(D):
    lv, pos = D["level"], D["pos"]
    dp = np.hypot(pos[..., 0] - POST[0], pos[..., 2] - POST[1])
    return round(float(((lv == 9) & (dp < 300)).sum()) / 10, 1), round(float(((lv == 9) & (dp < 60) & (pos[..., 1] > 950)).sum()) / 10, 1)


def read_dir(d):
    D = telemetry(str(d))
    near, allgp = gp_near(D)
    s300, top = stake_seconds(D)
    fr = frozen_bodies(str(d))
    return {"bodies": int(D["level"].shape[1]), "frontier_before_death": int(sum(fr)), "gp_within_300": near, "gp_course": allgp, "post_pounds": pounds(D), "s_within_300": s300, "s_on_top": top}


def main():
    ap = argparse.ArgumentParser(description="evaluation-only scoring of Aim runs and frozen reads from telemetry")
    ap.add_argument("--watch", default="", help="a squirrel_watch output directory")
    ap.add_argument("--train", default="", help="a training run directory (its telem/)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = {}
    if a.watch:
        rows = {r["arm"]: r for r in (json.loads(x) for x in open(Path(a.watch) / "watch.jsonl") if x.strip())}
        for d in sorted(Path(a.watch).glob("read_*")):
            if not d.is_dir() or not (d / "telem").exists():
                continue
            name = d.name[len("read_"):].rsplit("_u", 1)[0]
            w = rows.get(name, {})
            out[name] = read_dir(d) | {k: w.get(k) for k in ("BoB_before_death", "castle_before_death", "deaths", "mount_1600_before_death", "bob_seconds_into_life_median")}
    if a.train:
        D = telemetry(a.train)
        near, allgp = gp_near(D)
        s300, top = stake_seconds(D)
        bh = D["level"].size / 36000
        out["train"] = {"body_hours": round(bh, 2), "gp_within_300": near, "gp_course": allgp, "post_pounds": pounds(D), "s_within_300": s300, "s_on_top": top}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
