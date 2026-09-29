import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from couch.adapter.sm64_process import kill_children_with_parent

PY = sys.executable
ROOT = Path(__file__).resolve().parents[1]
HELD_E1 = "runs/s3/cache/b[34567]_e2[0-3]_*.npz"
RUNS = "b3=runs/s3/b3,b4=runs/s3/b4,b5=runs/s3/b5,b6=runs/s3/b6,b7=runs/s3/b7,b8=runs/s3/b8,b9=runs/s3/b9,p1=runs/b2/p1,p2=runs/b2/p2"
M1 = "runs/e1/m1/forward.pt"


def env(gpu):
    return os.environ | {"PYTHONPATH": str(ROOT), "HF_HUB_OFFLINE": "1", "PYTHONUTF8": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(gpu)}


def log(out, row):
    print(json.dumps(row), flush=True)
    with open(out / "learn.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")


def start(args, gpu, path):
    return subprocess.Popen([PY] + args, cwd=ROOT, env=env(gpu), stdout=open(path, "w"), stderr=subprocess.STDOUT)


def run(args, gpu, path, timeout=None):
    with open(path, "w") as f:
        return subprocess.run([PY] + args, cwd=ROOT, env=env(gpu), stdout=f, stderr=subprocess.STDOUT, timeout=timeout).returncode


def funnel(run_dir, split):
    p = subprocess.run([PY, "scripts/goals.py", f"E={run_dir}", "--split", str(split)], cwd=ROOT, env=env(""), capture_output=True, text=True)
    try:
        r = json.loads(p.stdout[p.stdout.index("{"):])
    except ValueError:
        return {"error": p.stdout[-300:] + p.stderr[-300:]}
    return {k: {v: (f["n"], f["hit"], f["lost"], f["near"]) for v, f in r[k]["funnel"].items()} for k in ("E_lo", "E_hi")}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--m", required=True, help="the consequence model the first round plays with")
    p.add_argument("--actor", required=True, help="the actor the first round plays with")
    p.add_argument("--reuse", required=True, help="M data files every refit keeps (comma separated); the actor searches over them too")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--minutes", type=float, default=20)
    p.add_argument("--envs", type=int, default=24)
    p.add_argument("--seed", type=int, default=41000)
    p.add_argument("--eval-seed", type=int, default=31002)
    p.add_argument("--eval-envs", type=int, default=12)
    p.add_argument("--guard", type=float, default=0.82, help="a refit of M is kept only if its AUC on E1's held-out attempts is at least this")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--rows", type=int, default=250000)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--disk", type=float, default=15.0)
    p.add_argument("--gpus", default="1,2", help="practice GPU, evaluation GPU (PCI order)")
    p.add_argument("--play", nargs=argparse.REMAINDER, required=True, help="scripts/play.py arguments shared by practice and evaluation (after --play)")
    a = p.parse_args()
    kill_children_with_parent()
    assert "--envs" not in a.play and "--film" not in a.play and "--stride" not in a.play and "--seed" not in a.play
    out, (ga, gb) = Path(a.out), a.gpus.split(",")
    out.mkdir(parents=True, exist_ok=True)
    m, actor, reuse, rejected = a.m, a.actor, a.reuse, 0
    held = ",".join(f"r{{r}}_e{e:02d}" for e in range(a.envs - 4, a.envs))
    for r in range(1, a.rounds + 2):
        free = shutil.disk_usage(ROOT).free / 2 ** 30
        if free < a.disk:
            log(out, {"round": r, "stop": f"disk {free:.1f} GB free"})
            break
        rd, prefix, t0 = out / f"r{r}", f"r{r}", time.time()
        (rd / "play").mkdir(parents=True, exist_ok=True)
        (rd / "eval").mkdir(exist_ok=True)
        common = ["--stride", "1", "--mpc", m, "--actor", actor] + a.play
        ev = start(["scripts/play.py", "--run", str(rd / "eval"), "--minutes", str(a.minutes), "--seed", str(a.eval_seed), "--envs", str(a.eval_envs), "--film", str(a.eval_envs), "--practice-from", str(a.eval_envs // 2)] + common, gb, rd / "eval.log")
        if r <= a.rounds:
            played = run(["scripts/play.py", "--run", str(rd / "play"), "--minutes", str(a.minutes), "--seed", str(a.seed + r), "--envs", str(a.envs), "--film", str(a.envs), "--practice"] + common, ga, rd / "play.log", timeout=a.minutes * 60 + 1800)
        try:
            ev.wait(timeout=a.minutes * 60 + 1800)
        except subprocess.TimeoutExpired:
            ev.kill()
        log(out, {"round": r, "m": m, "actor": actor, "eval": ev.returncode, "funnel": funnel(rd / "eval", a.eval_envs // 2), "min": round((time.time() - t0) / 60, 1)})
        if r > a.rounds:
            break
        if played:
            log(out, {"round": r, "stop": f"practice play returned {played}"})
            break
        ex = run(["scripts/forward.py", "extract", "--run", str(rd / "play"), "--out", str(out / "cache"), "--prefix", prefix], gb, rd / "extract.log")
        films = len(list((out / "cache").glob(f"{prefix}_*.npz")))
        log(out, {"round": r, "extract": ex, "films": films, "min": round((time.time() - t0) / 60, 1)})
        if not films:
            break
        new = out / f"m{r}" / "forward.pt"
        new.parent.mkdir(exist_ok=True)
        fit = run(["scripts/forward.py", "fit", "--cache", str(out / "cache" / f"{prefix}_*.npz"), "--out", str(new), "--reuse", reuse, "--init", m, "--lr", "3e-4", "--epochs", str(a.epochs),
                   "--heads", "5", "--act", "40", "--repeat", "3", "--held", held.format(r=r)], ga, new.parent / "fit.log")
        res = {}
        if not fit and new.exists():
            path = new.parent / "guard_e1.json"
            run(["scripts/forward.py", "attempts", "--out", str(path), "--nets", f"m={new},prev={m}", "--m", "none", "--files", HELD_E1, "--landings", HELD_E1, "--runs", f"{RUNS},{prefix}={rd / 'play'}", "--workers", "12"], ga, path.with_suffix(".log"))
            g = json.loads(path.read_text()) if path.exists() else {}
            res = {"all": g.get("all"), "landings": g.get("landings")}
        kept = bool(res.get("all")) and res["all"]["m"] >= a.guard
        rejected = 0 if kept else rejected + 1
        log(out, {"round": r, "fit": fit, "guard": res, "kept": kept, "min": round((time.time() - t0) / 60, 1)})
        if new.with_suffix(".data.npz").exists():
            reuse = reuse + "," + str(new.with_suffix(".data.npz"))
        if kept:
            m = str(new)
        an = out / f"a{r}" / "actor.pt"
        an.parent.mkdir(exist_ok=True)
        af = run(["scripts/actor.py", "--models", f"{m},{M1}", "--data", reuse, "--out", str(an), "--rows", str(a.rows), "--steps", str(a.steps), "--recent", "1", "--seed", str(r)], gb, an.parent / "fit.log")
        ev_json = an.with_suffix(".eval.json")
        e = json.loads(ev_json.read_text()) if ev_json.exists() else {}
        log(out, {"round": r, "actor_fit": af, "held_nll": e.get("held_nll"), "level_go": (e.get("held") or {}).get("go", {}).get("level"), "min": round((time.time() - t0) / 60, 1)})
        if af or not an.exists():
            break
        actor = str(an)
        if rejected >= 2:
            log(out, {"round": r, "stop": "two consecutive guard rejections"})
            break
    log(out, {"final": {"m": m, "actor": actor}})


if __name__ == "__main__":
    main()
