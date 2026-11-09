import collections
import json
import sys
from pathlib import Path

import numpy as np


def rows(path):
    return [json.loads(l) for l in open(path)] if path.exists() else []


def proc(run):
    ev, log = rows(run / "events.jsonl"), rows(run / "log.jsonl")
    bh = log[-1]["body_hours"] if log else 0.0
    pr = json.loads((run.parent / f"post_read_{run.name}.json").read_text()) if (run.parent / f"post_read_{run.name}.json").exists() else {}
    births = [e for e in ev if e["kind"] == "birth"]
    sd = [r["press_body_sd"] for r in log if "press_body_sd" in r]
    return {"body_h": round(bh, 1), "stars": sum(e["kind"] == "star" for e in ev), "births": len(births), "why": dict(collections.Counter(e["why"] for e in births)),
            "pop": log[-1].get("pop") if log else None, "post_pounds": pr.get("pound_landings_on_post"), "releases": pr.get("pounds", {}).get("lives_with_3"),
            "two_pounds": pr.get("pounds", {}).get("lives_with_2"), "stake_top": pr.get("stake_top", {}).get("episodes"),
            "course_share": round(pr["course_body_h"] / bh, 3) if pr and bh else None,
            "press_sd_mean": {k: round(float(np.mean([s[k] for s in sd])), 4) for k in ("A", "B", "Z")} if sd else None,
            "ms_tick": round(sum(log[-1]["ms_per_tick"].values()), 1) if log else None}


if __name__ == "__main__":
    out = {}
    for card in sys.argv[1:]:
        for run in sorted(Path(card).glob("*/config.json")):
            out[f"{Path(card).parent.name}/{run.parent.name}"] = proc(run.parent)
    arms = collections.defaultdict(lambda: collections.Counter())
    for k, v in out.items():
        arm = "evolve" if "/evolve" in k else "control" if "/control" in k else k
        for f in ("body_h", "stars", "births", "post_pounds", "releases", "two_pounds", "stake_top"):
            arms[arm][f] += v[f] or 0
    print(json.dumps({"procs": out, "arms": {a: dict(c) | {"stars_per_100bh": round(100 * c["stars"] / max(c["body_h"], 1e-9), 2),
                                                           "releases_per_100bh": round(100 * c["releases"] / max(c["body_h"], 1e-9), 2)} for a, c in arms.items()}}, indent=1))
