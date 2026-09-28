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


def env(gpu):
    return os.environ | {"PYTHONPATH": str(ROOT), "HF_HUB_OFFLINE": "1", "PYTHONUTF8": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(gpu)}


def log(out, row):
    print(json.dumps(row), flush=True)
    with open(out / "learn.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")


def run(args, gpu, path, timeout=None):
    with open(path, "w") as f:
        return subprocess.run([PY] + args, cwd=ROOT, env=env(gpu), stdout=f, stderr=subprocess.STDOUT, timeout=timeout).returncode


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--m", required=True, help="the consequence model the first round plays with")
    p.add_argument("--reuse", required=True, help="data files every refit keeps")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--minutes", type=float, default=25)
    p.add_argument("--seed", type=int, default=21000)
    p.add_argument("--guard", type=float, default=0.82, help="a refit is kept only if its AUC on E1's held-out attempts is at least this")
    p.add_argument("--disk", type=float, default=15.0, help="stop when fewer GB than this are free")
    p.add_argument("--gpus", default="1,2", help="play GPU, learn GPU (PCI order)")
    p.add_argument("--play", nargs=argparse.REMAINDER, required=True, help="scripts/play.py arguments shared by every round (after --play)")
    a = p.parse_args()
    kill_children_with_parent()
    k = {x: a.play[a.play.index(x) + 1] for x in ("--envs", "--film", "--stride") if x in a.play}
    assert k.get("--stride") == "1" and int(k.get("--film", 0)) >= int(k.get("--envs", 16)), "learning needs every env filmed at stride 1"
    out, (ga, gb) = Path(a.out), a.gpus.split(",")
    out.mkdir(parents=True, exist_ok=True)
    m, reuse, rejected = a.m, a.reuse, 0
    for r in range(1, a.rounds + 1):
        free = shutil.disk_usage(ROOT).free / 2 ** 30
        if free < a.disk:
            log(out, {"round": r, "stop": f"disk {free:.1f} GB free"})
            break
        rd, prefix = out / f"r{r}", f"r{r}"
        rd.mkdir(exist_ok=True)
        t0 = time.time()
        ex = subprocess.Popen([PY, "scripts/forward.py", "extract", "--run", str(rd), "--out", str(out / "cache"), "--prefix", prefix, "--follow"], cwd=ROOT, env=env(gb), stdout=open(rd / "extract.log", "w"), stderr=subprocess.STDOUT)
        try:
            played = run(["scripts/play.py", "--run", str(rd), "--minutes", str(a.minutes), "--seed", str(a.seed + r), "--mpc", m] + a.play, ga, rd / "stdout.log", timeout=a.minutes * 60 + 1800)
            (rd / "DONE").write_text(str(played))
            ex.wait(timeout=3600)
        finally:
            if ex.poll() is None:
                ex.kill()
        films = len(list((out / "cache").glob(f"{prefix}_*.npz")))
        log(out, {"round": r, "played": played, "extract": ex.returncode, "m": m, "films": films, "skipped": len(list((out / "cache").glob(f"{prefix}_*.skip"))), "min": round((time.time() - t0) / 60, 1)})
        if played or not films:
            break
        new = out / f"m{r}" / "forward.pt"
        new.parent.mkdir(exist_ok=True)
        fit = run(["scripts/forward.py", "fit", "--cache", str(out / "cache" / f"{prefix}_*.npz"), "--out", str(new), "--reuse", reuse, "--init", m, "--lr", "3e-4", "--epochs", "6",
                   "--heads", "5", "--act", "40", "--repeat", "3", "--held", f"{prefix}_e20,{prefix}_e21,{prefix}_e22,{prefix}_e23"], gb, new.parent / "fit.log")
        res = {}
        if not fit and new.exists():
            for name, files, extra in (("e1", HELD_E1, ["--landings", HELD_E1]), (prefix, str(out / "cache" / f"{prefix}_e2[0-3]_*.npz"), [])):
                path = new.parent / f"guard_{name}.json"
                path.unlink(missing_ok=True)
                run(["scripts/forward.py", "attempts", "--out", str(path), "--nets", f"m={new},prev={m}", "--m", "none", "--files", files, "--runs", f"{RUNS},{prefix}={rd}", "--workers", "12"] + extra, gb, path.with_suffix(".log"))
                g = json.loads(path.read_text()) if path.exists() else {}
                res[name] = {"all": g.get("all"), "landings": g.get("landings")}
        kept = bool(res.get("e1", {}).get("all")) and res["e1"]["all"]["m"] >= a.guard
        rejected = 0 if kept else rejected + 1
        log(out, {"round": r, "fit": fit, "attempts": res, "kept": kept, "min": round((time.time() - t0) / 60, 1)})
        if new.with_suffix(".data.npz").exists():
            reuse = reuse + "," + str(new.with_suffix(".data.npz"))
        if kept:
            m = str(new)
        if rejected >= 2:
            log(out, {"round": r, "stop": "two consecutive guard rejections"})
            break
    log(out, {"final": m})


if __name__ == "__main__":
    main()
