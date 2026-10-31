import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lean_score import score, sheet


def read(a, ckpt, name):
    out = Path(a.out) / name
    cmd = [sys.executable, str(Path(__file__).resolve().parent / "lean.py"), "--run", str(out), "--init", str(ckpt), "--frozen", "1", "--envs", str(a.envs), "--hours", str(a.envs * a.minutes / 60),
           "--seed", str(a.seed), "--restart-every", "100", "--reader", a.reader, "--place", a.place, "--device", a.device, "--gpus", a.gpus]
    t0 = time.time()
    with open(str(out) + ".log", "a") as fh:
        rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode
    row = {"name": name, "ckpt": str(ckpt), "rc": rc, "seconds": round(time.time() - t0, 1)}
    if rc == 0:
        row |= score(out)
        sheet(out, str(out) + ".jpg")
    with open(Path(a.out) / "watch.jsonl", "a") as fh:
        fh.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


def main():
    ap = argparse.ArgumentParser(description="frozen reads from power-on of each new checkpoint of a lean run (telemetry for evaluation only)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--run", default="", help="learning run whose ckpt_u*.pt are read as they appear")
    ap.add_argument("--ref", default="", help="name=checkpoint,... read once first")
    ap.add_argument("--until", default="", help="stop once this file exists and every checkpoint has been read")
    ap.add_argument("--reader", required=True)
    ap.add_argument("--place", required=True)
    ap.add_argument("--envs", type=int, default=48)
    ap.add_argument("--minutes", type=float, default=6.0)
    ap.add_argument("--seed", type=int, default=9001)
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--gpus", default="2")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for kv in filter(None, a.ref.split(",")):
        name, ckpt = kv.split("=", 1)
        read(a, ckpt, f"{name}_s{a.seed}")
    done = set()
    while a.run:
        ks = sorted((int(p.stem.split("_u")[1]), p) for p in Path(a.run).glob("ckpt_u*.pt"))
        todo = [(k, p) for k, p in ks if k not in done]
        for k, p in todo:
            done.add(k)
            read(a, p, f"u{k}_s{a.seed}")
        if not todo:
            if a.until and os.path.exists(a.until):
                break
            time.sleep(20)


if __name__ == "__main__":
    if not {"-h", "--help"} & set(sys.argv) and f"/runs/lab/{os.environ.get('LAB_CARD', '-')}/" not in str(Path(__file__).resolve()):
        raise SystemExit("start this with scripts/lab.py launch <card> (AGENTS.md, protocol 2)")
    main()
