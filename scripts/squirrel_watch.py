import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ladder import score
from landings import telemetry


def water(run):
    D = telemetry(run)
    on = D["level"] == 16
    sub = ((D["action"].astype(np.int64) & 0x1C0) == 0x0C0) & on
    door = np.where(on, np.hypot(D["pos"][..., 0], D["pos"][..., 2] + 3155), np.inf)
    return {"water_share_grounds": round(float(sub.sum() / max(on.sum(), 1)), 4), "door_dist_min_median": round(float(np.median(door.min(0))), 0),
            "door_dist_end_median": round(float(np.median(np.where(np.isfinite(door[-1]), door[-1], 0))), 0)}


def hurt(run):
    D = telemetry(run)
    hp, lv, act = D["health"].astype(np.int64), D["level"], D["action"].astype(np.int64)
    play = (act != 0) & (hp >= 0x100)
    w = np.where(play, np.minimum(hp >> 8, 8), -1)
    pair = (w[1:] >= 0) & (w[:-1] >= 0) & (lv[1:] == lv[:-1])
    drop = np.vstack([np.zeros((1, w.shape[1]), bool), pair & (w[1:] < w[:-1])])
    units = np.vstack([np.zeros((1, w.shape[1])), np.where(pair & (w[1:] < w[:-1]), w[:-1] - w[1:], 0)])
    wet = (act & 0x1C0) == 0x0C0
    ev = 0
    for i in range(w.shape[1]):
        d = np.flatnonzero(drop[:, i])
        ev += int((np.diff(d, prepend=-100) > 10).sum())
    minutes = play.sum() / 600
    return {"hurt_events_per_body_min": round(ev / max(minutes, 1e-9), 4), "units_lost_per_body_min": round(float(units.sum()) / max(minutes, 1e-9), 4),
            "units_lost_water_per_body_min": round(float(units[wet].sum()) / max(minutes, 1e-9), 4), "play_minutes": round(float(minutes), 1)}


def presses(run):
    rows = [json.loads(x) for x in open(Path(run) / "log.jsonl") if x.strip()] if (Path(run) / "log.jsonl").exists() else []
    rows = [r for r in rows if "press" in r]
    if not rows:
        return {}
    return {"press": {k: round(float(np.mean([r["press"][k] for r in rows])), 3) for k in rows[0]["press"]}, "stick_entropy": round(float(np.mean([r["stick_entropy"] for r in rows])), 3),
            "env_steps_per_s": round(float(np.mean([r["env_steps_per_s"] for r in rows])), 1)}


def read(a, name, ckpt, updates):
    run = Path(a.out) / f"read_{name}_u{updates}"
    cmd = [sys.executable, str(Path(__file__).resolve().parent / "squirrel.py"), "--run", str(run), "--frozen", "1", "--rt", "0", "--envs", str(a.envs), "--hours", str(a.envs * a.minutes / 60),
           "--ckpt", str(ckpt), "--device", a.device, "--gpus", a.gpus, "--seed", str(a.seed), "--archive", "1", "--size", a.size, "--kappa", str(a.kappa), "--plan", str(a.plan), "--plan-q", str(a.plan_q), "--log-every", "15"] + (["--stick", str(a.stick)] if a.stick is not None else []) + (["--nav", str(a.nav)] if a.nav is not None else [])
    t0 = time.time()
    for attempt in range(2):
        if attempt:
            run = Path(str(run) + "_retry")
            cmd[cmd.index("--run") + 1] = str(run)
        with open(str(run) + ".log", "a") as fh:
            rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode
        if rc == 0:
            break
    row = {"arm": name, "updates": updates, "ckpt": str(ckpt), "rc": rc, "seconds": round(time.time() - t0, 1)}
    if rc == 0:
        S, _ = score([run])
        st = S["stages"]
        row |= {"bodies": S["bodies"], "deaths": S["deaths"], "warp_castle_lives": S["castle_lives_after_a_grounds_death"],
                **{f"{k}_before_death": st[k]["bodies_before_first_death"] for k in ("door", "castle", "painting room", "BoB")},
                **{f"{k}_any": st[k]["bodies_any"] for k in ("castle", "BoB")}, "castle_seconds_median": st["castle"]["seconds_into_life_median"],
                "bob_seconds_into_life_median": st["BoB"]["seconds_into_life_median"], "lawn_any": st["lawn"]["bodies_any"], "high_1600_before_death": S["bob"].get("bodies_high_1600", 0), "mount_1600_before_death": S["bob"].get("bodies_mount_1600", 0), "bob": S["bob"]}
        row |= water(run) | presses(run) | hurt(run)
        subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "squirrel_sheet.py"), str(run), "--out", str(run) + ".jpg"], capture_output=True)
    with open(Path(a.out) / "watch.jsonl", "a") as fh:
        fh.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


def main():
    ap = argparse.ArgumentParser(description="frozen lock-step gameplay reads from power-on of every new checkpoint (evaluator telemetry only; nothing reaches the learner)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", default="", help="name=run_dir,...: read each new ckpt_u<k>.pt")
    ap.add_argument("--ref", default="", help="name=checkpoint,...: read once at the start")
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--minutes", type=float, default=3.0, help="game minutes per body")
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--gpus", default="2")
    ap.add_argument("--seed", type=int, default=9001)
    ap.add_argument("--size", default="S")
    ap.add_argument("--kappa", type=float, default=0.01, help="the planner's pessimism weight, the same for every read")
    ap.add_argument("--plan-q", type=float, default=0.0, help="search ranks end states by this quantile of the outcome head (0 = critic mean)")
    ap.add_argument("--plan", type=int, default=1, help="imagined candidates per tick in reads (1 = the actor alone; the single-rollout planner ranks candidates by noise, R160)")
    ap.add_argument("--nav", type=float, default=None, help="every read uses the map navigator on this share of ticks (default: each checkpoint's own)")
    ap.add_argument("--stick", type=float, default=None, help="every read holds the previous pad with this probability (the same for every checkpoint; default: each checkpoint's own)")
    ap.add_argument("--delay", type=float, default=0.0, help="seconds to wait before the first read (stagger parallel watchers: game ports are picked without cross-process locking)")
    ap.add_argument("--until", default="", help="stop once this file exists and every checkpoint present has been read")
    ap.add_argument("--last", type=int, default=1, help="read this many of the newest unread checkpoints per arm on each pass (started after training: the last N, one after the other)")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    time.sleep(a.delay)
    for kv in filter(None, a.ref.split(",")):
        name, ckpt = kv.split("=", 1)
        read(a, name, ckpt, 0)
    arms = dict(kv.split("=", 1) for kv in filter(None, a.arms.split(",")))
    done = {k: set() for k in arms}
    while arms:
        finished = bool(a.until) and os.path.exists(a.until)
        todo = []
        for name, d in arms.items():
            ks = sorted(int(p.stem.split("_u")[1]) for p in Path(d).glob("ckpt_u*.pt"))
            ks = [k for k in ks if k not in done[name]]
            if ks:
                done[name] |= set(ks)
                todo += [(name, d, k) for k in ks[-max(a.last, 1):]]
        for name, d, k in todo:
            read(a, name, Path(d) / f"ckpt_u{k}.pt", k)
        if finished and not todo:
            break
        if not todo:
            time.sleep(15)


if __name__ == "__main__":
    if not {"-h", "--help"} & set(sys.argv) and f"/runs/lab/{os.environ.get('LAB_CARD', '-')}/" not in str(Path(__file__).resolve()):
        raise SystemExit("start this with scripts/lab.py launch <card> (AGENTS.md, protocol 2)")
    main()
