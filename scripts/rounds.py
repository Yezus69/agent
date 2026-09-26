import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

A = Path(__file__).resolve().parents[1]
PY = "C:/Program Files/Python310/python.exe"
EXE = str(A / "binaries" / "v2" / "sm64.us.strict.exe")
p = argparse.ArgumentParser()
p.add_argument("--root", required=True)
p.add_argument("--policy", required=True)
p.add_argument("--map", required=True)
p.add_argument("--locator")
p.add_argument("--grow-from", nargs="*", default=[])
p.add_argument("--rounds", type=int, default=6)
p.add_argument("--start", type=int, default=2)
p.add_argument("--minutes", type=float, default=60)
p.add_argument("--envs", type=int, default=24)
a = p.parse_args()
root = Path(a.root)


def env(gpu):
    return os.environ | {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONPATH": str(A), "HF_HUB_OFFLINE": "1"}


def note(row):
    row = {"time": time.strftime("%H:%M:%S")} | row
    print(json.dumps(row), flush=True)
    with open(root / "rounds.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")


def grow(k, mp, runs):
    out = root / f"map{k}.pt"
    r = subprocess.run([PY, "scripts/grow.py", str(out), "--map", mp, "--runs", *runs, "--frames", "800", "--gpu", "2"], cwd=A, env=env(2), stdout=open(root / f"grow{k}.log", "w"), stderr=subprocess.STDOUT)
    if r.returncode or not out.exists():
        note({"round": k, "grow": "failed", "keep": mp})
        return mp, None
    lo = root / f"loc{k}"
    r = subprocess.run([PY, "scripts/locate.py", "--map", str(out), "--out", str(lo), "--save", str(lo / "locator.pt"), "--steps", "6000", "--skip", str(A / "runs/m1/loc/hud_skip.npy"), "--avatar", str(A / "runs/h0/avatar/avatar.pt"), "--stride", "20", str(A / "runs/h0/c1/episodes/e19_00002.npz")], cwd=A, env=env(2), stdout=open(root / f"locate{k}.log", "w"), stderr=subprocess.STDOUT)
    if r.returncode or not (lo / "locator.pt").exists():
        note({"round": k, "locator": "failed", "keep": mp})
        return mp, None
    info = json.load(open(str(out) + ".json"))
    note({"round": k, "map": str(out), "frames_new": info.get("frames_new"), "registered_new": info.get("registered_new")})
    return str(out), str(lo / "locator.pt")


def own(run):
    v = [json.loads(l) for l in open(run / "visits.jsonl")] if (run / "visits.jsonl").exists() else []
    tail = v[-60:]
    return {"visits": len(v), "best_med": float(np.median([x["best"] for x in tail])) if tail else -1e9, "best_max": float(max([x["best"] for x in v], default=-1e9))}


def evalonly(run):
    e = [json.loads(l) for l in open(run / "eval_episodes.jsonl")] if (run / "eval_episodes.jsonl").exists() else []
    ys = [x["course_y_max"] for x in e if x["course_y_max"] is not None]
    return {"EVAL_ONLY_course": f"{sum(x['course'] >= 0 for x in e)}/{len(e)}", "EVAL_ONLY_y_med": float(np.median(ys)) if ys else None, "EVAL_ONLY_y_gt1000": sum(y > 1000 for y in ys), "EVAL_ONLY_y_max": max(ys, default=None)}


pol, mp, loc = a.policy, a.map, a.locator
if a.grow_from:
    mp, l2 = grow(a.start - 1, mp, a.grow_from)
    loc = l2 or loc
base = None
for k in range(a.start, a.start + a.rounds):
    if (root / "STOP").exists():
        break
    runs = []
    procs = []
    for s, gpu in (("a", 1), ("b", 2)):
        run = root / f"r{k}{s}"
        run.mkdir(parents=True, exist_ok=True)
        runs.append(run)
        procs.append(subprocess.Popen([PY, "scripts/play.py", "--run", str(run), "--minutes", str(a.minutes), "--envs", str(a.envs), "--shards", "6", "--episode-ticks", "3000", "--seed", str(9000 + 10 * k + gpu), "--buttons", "A,B,Z,C_LEFT,C_RIGHT", "--policy", pol, "--learn", str(run / "policy.pt"), "--senses", f"{loc},{mp}", "--beta-off", "3.0", "--exe", EXE, "--film", "8", "--stride", "1"], cwd=A, env=env(gpu), stdout=open(run / "stdout.log", "w"), stderr=subprocess.STDOUT))
    for q in procs:
        q.wait()
    stats = {r.name: own(r) | evalonly(r) for r in runs}
    note({"round": k, "policy_in": pol, "stats": stats})
    good = [r for r in runs if (r / "policy.pt").exists() and own(r)["visits"] > 0]
    if good:
        best = max(good, key=lambda r: own(r)["best_med"])
        if base is None or own(best)["visits"] >= 0.6 * base:
            pol, base = str(best / "policy.pt"), own(best)["visits"]
            note({"round": k, "next_policy": pol, "chosen_by": "own-senses best_med"})
        else:
            note({"round": k, "revert": pol, "reason": "course entries collapsed (own senses)"})
    mp, l2 = grow(k, mp, [str(r) for r in runs])
    loc = l2 or loc
note({"done": True, "policy": pol, "map": mp, "locator": loc})
