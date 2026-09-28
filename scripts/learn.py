import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PY = sys.executable
ROOT = Path(__file__).resolve().parents[1]
HELD_E1 = "runs/s3/cache/b[34567]_e2[0-3]_*.npz"


def env(gpu):
    return os.environ | {"PYTHONPATH": str(ROOT), "HF_HUB_OFFLINE": "1", "PYTHONUTF8": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(gpu)}


def log(out, row):
    print(json.dumps(row), flush=True)
    with open(out / "learn.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--m", required=True, help="the consequence model the first round plays with")
    p.add_argument("--reuse", required=True, help="data files every refit keeps")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--minutes", type=float, default=25)
    p.add_argument("--seed", type=int, default=21000)
    p.add_argument("--play", nargs=argparse.REMAINDER, required=True, help="scripts/play.py arguments shared by every round (after --play)")
    p.add_argument("--guard", type=float, default=0.82, help="a refit is kept only if its AUC on E1's held-out attempts is at least this")
    p.add_argument("--gpus", default="1,2", help="play GPU, learn GPU (PCI order)")
    a = p.parse_args()
    out, (ga, gb) = Path(a.out), a.gpus.split(",")
    out.mkdir(parents=True, exist_ok=True)
    m, reuse = a.m, a.reuse
    for r in range(1, a.rounds + 1):
        run, prefix = out / f"r{r}", f"r{r}"
        run.mkdir(exist_ok=True)
        t0 = time.time()
        ex = subprocess.Popen([PY, "scripts/forward.py", "extract", "--run", str(run), "--out", str(out / "cache"), "--prefix", prefix, "--follow"], cwd=ROOT, env=env(gb), stdout=open(run / "extract.log", "w"), stderr=subprocess.STDOUT)
        play = subprocess.run([PY, "scripts/play.py", "--run", str(run), "--minutes", str(a.minutes), "--seed", str(a.seed + r), "--mpc", m] + a.play, cwd=ROOT, env=env(ga), stdout=open(run / "stdout.log", "w"), stderr=subprocess.STDOUT)
        (run / "DONE").write_text(str(play.returncode))
        ex.wait()
        log(out, {"round": r, "played": play.returncode, "m": m, "min": round((time.time() - t0) / 60, 1), "films": len(list((out / "cache").glob(f"{prefix}_*.npz")))})
        if play.returncode:
            break
        new = out / f"m{r}" / "forward.pt"
        new.parent.mkdir(exist_ok=True)
        fit = subprocess.run([PY, "scripts/forward.py", "fit", "--cache", str(out / "cache" / f"{prefix}_*.npz"), "--out", str(new), "--reuse", reuse, "--init", m, "--lr", "3e-4", "--epochs", "6",
                              "--heads", "5", "--act", "40", "--repeat", "3", "--held", f"{prefix}_e20,{prefix}_e21,{prefix}_e22,{prefix}_e23"], cwd=ROOT, env=env(gb), stdout=open(new.parent / "fit.log", "w"), stderr=subprocess.STDOUT)
        res = {}
        for name, files in (("e1", HELD_E1), (prefix, str(out / "cache" / f"{prefix}_e2[0-3]_*.npz"))):
            path = new.parent / f"guard_{name}.json"
            subprocess.run([PY, "scripts/forward.py", "attempts", "--out", str(path), "--nets", f"m={new},prev={m}", "--m", "none", "--files", files, "--workers", "12"],
                           cwd=ROOT, env=env(gb), stdout=open(path.with_suffix(".log"), "w"), stderr=subprocess.STDOUT)
            res[name] = json.loads(path.read_text()).get("all") if path.exists() else None
        kept = not fit.returncode and bool(res["e1"]) and res["e1"]["m"] >= a.guard
        log(out, {"round": r, "fit": fit.returncode, "attempts": res, "kept": kept, "min": round((time.time() - t0) / 60, 1)})
        reuse = reuse + "," + str(new.with_suffix(".data.npz"))
        if kept:
            m = str(new)
    log(out, {"final": m})


if __name__ == "__main__":
    main()
