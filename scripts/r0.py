import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import psutil

from couch.adapter.fleet import START, TELEM, Fleet

EPISODE, PREFIX, QUALITY = 1200, (30, 100), 90
ROOT = Path("runs/r0/sm64-fleet")


def uniform(n, rng):
    a = rng.integers(0, 3, (n, 15))
    a[:, 0] = rng.integers(0, 25, n)
    return a


def random_policy(n, rng):
    return lambda: uniform(n, rng)


def forward_policy(n, rng):
    a = np.zeros((n, 15), int)
    a[:, 0] = 22
    return lambda: a.copy()


def babble_policy(n, rng):
    stick, left, hold = np.zeros(n, int), np.zeros(n, int), np.zeros((n, 3), int)

    def act():
        new = left == 0
        stick[new] = rng.integers(0, 25, new.sum())
        left[new] = rng.integers(3, 21, new.sum())
        left[:] -= 1
        a = np.zeros((n, 15), int)
        a[:, 0] = stick
        start = (hold == 0) & (rng.random((n, 3)) < 0.05)
        tap = start & (rng.random((n, 3)) < 0.5)
        hold[start & ~tap] = rng.integers(2, 11, (start & ~tap).sum())
        a[:, 1:4] = np.where(hold > 0, 2, tap)
        hold[hold > 0] -= 1
        c = rng.random(n) < 0.02
        a[c, 5 + rng.integers(0, 4, c.sum())] = 1
        return a

    return act


POLICIES = {"random": random_policy, "forward": forward_policy, "babble": babble_policy}
POLICY_ID = {"random": 0, "forward": 1, "babble": 2}


def encode(rgb):
    return cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, QUALITY])[1].tobytes()


def git():
    rev = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip())
    return rev, dirty


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [p, max(0.0, c - h), min(1.0, c + h)]


def episode_metrics(telem, prefix):
    e = telem[prefix : prefix + EPISODE + 1]
    out = e["level"] == 16
    d = np.hypot(e["x"] - telem["x"][0], e["z"] - telem["z"][0])[out]
    return {
        "start16": bool(out[0]),
        "entry": bool(out[0] and (e["level"] == 6).any()),
        "entry_tick": int(np.argmax(e["level"] == 6)) if (e["level"] == 6).any() else -1,
        "death": bool((e["flags"] & 2).any()),
        "max_disp": float(d.max()) if d.size else 0.0,
        "mean_disp": float(d.mean()) if d.size else 0.0,
        "mean_y": float(e["y"][out].mean()) if d.size else 0.0,
        "levels": sorted({int(v) for v in e["level"]}),
        "stars": int(e["stars"].max()),
    }


def summarize(rows):
    n = len(rows)
    levels = {}
    for r in rows:
        for v in r["levels"]:
            levels[v] = levels.get(v, 0) + 1
    return {
        "episodes": n,
        "start16": sum(r["start16"] for r in rows),
        "entry": wilson(sum(r["entry"] for r in rows), n),
        "death": wilson(sum(r["death"] for r in rows), n),
        "mean_of_max_disp": float(np.mean([r["max_disp"] for r in rows])),
        "max_disp": float(np.max([r["max_disp"] for r in rows])),
        "mean_disp": float(np.mean([r["mean_disp"] for r in rows])),
        "mean_y": float(np.mean([r["mean_y"] for r in rows])),
        "episodes_visiting_level": levels,
        "max_stars": max(r["stars"] for r in rows),
    }


def run(policy, episodes, n, out, seed, frames, framebuffer=(320, 240), adapters=(None,)):
    out = Path(out)
    rev, dirty = git()
    rng = np.random.default_rng(seed)
    fleet = Fleet(n, out / "sims", seed, framebuffer, adapters)
    pool = ThreadPoolExecutor(n)
    rows, ticks, nbytes, t0 = [], 0, 0, time.time()
    T = PREFIX[1] + EPISODE
    try:
        for r in range(-(-episodes // n)):
            if r:
                fleet.reset()
            prefix = rng.integers(PREFIX[0], PREFIX[1] + 1, n)
            act = POLICIES[policy](n, rng)
            actions, telem = np.zeros((T, n, 15), np.int8), np.zeros((T + 1, n), TELEM)
            blobs = [[] for _ in range(n)]
            obs, telem[0] = fleet.recv(), fleet.telem()
            for t in range(T):
                a = np.where((t < prefix)[:, None], uniform(n, rng), act())
                a[:, START] = 0
                fleet.send(a)
                if frames:
                    for i, b in enumerate(pool.map(encode, obs)):
                        blobs[i].append(b)
                obs = fleet.recv()
                actions[t], telem[t + 1] = a, fleet.telem()
            for i in range(n):
                L = int(prefix[i]) + EPISODE
                ep = out / f"ep{r * n + i:05d}"
                ep.mkdir(parents=True, exist_ok=True)
                np.save(ep / "actions.npy", actions[:L, i])
                telem[: L + 1, i].tofile(ep / "telem.bin")
                m = episode_metrics(telem[:, i], int(prefix[i]))
                meta = {
                    "git": rev,
                    "dirty": dirty,
                    "seed": fleet.sims[i].proc.seed,
                    "policy": policy,
                    "framebuffer": list(framebuffer),
                    "prefix": int(prefix[i]),
                    "ticks": L,
                    "layout": "frame[t], telem[t] -> actions[t] -> frame[t+1], telem[t+1]; t < prefix uniform-random",
                    "jpeg_quality": QUALITY if frames else None,
                    "metrics": m,
                }
                if frames:
                    blobs[i].append(encode(obs[i]))
                    keep = blobs[i][: L + 1]
                    (ep / "frames.bin").write_bytes(b"".join(keep))
                    np.save(ep / "offsets.npy", np.cumsum([0] + [len(b) for b in keep], dtype=np.int64))
                    nbytes += sum(len(b) for b in keep)
                (ep / "meta.json").write_text(json.dumps(meta, indent=1))
                rows.append(m)
                ticks += L
            s = summarize(rows)
            print(
                f"{policy} round {r} episodes {len(rows)} ticks {ticks} wall {time.time() - t0:.0f}s "
                f"entry {s['entry'][0]:.3f} death {s['death'][0]:.3f}",
                flush=True,
            )
    finally:
        fleet.close()
    s = summarize(rows) | {
        "policy": policy,
        "n": n,
        "seed": seed,
        "git": rev,
        "dirty": dirty,
        "logged_ticks": ticks,
        "stepped_ticks": T * -(-episodes // n) * n,
        "frame_bytes": nbytes,
        "wall_s": time.time() - t0,
    }
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    return s


def report(root):
    for d in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        metas = [json.loads(m.read_text()) for m in d.glob("shard*/ep*/meta.json")]
        if metas:
            s = summarize([m["metrics"] for m in metas]) | {"logged_ticks": sum(m["ticks"] for m in metas)}
            s |= {"episode_ticks": EPISODE * len(metas), "git": sorted({m["git"] for m in metas})}
            (d / "report.json").write_text(json.dumps(s, indent=1))
            print(d.name, json.dumps(s), flush=True)


def gpu_map():
    rows = subprocess.run(["nvidia-smi", "pmon", "-c", "1"], capture_output=True, text=True).stdout.splitlines()
    counts = {}
    for row in rows:
        f = row.split()
        if len(f) > 2 and "sm64" in f[-1]:
            counts[f[0]] = counts.get(f[0], 0) + 1
    return counts


def graphed(enc, shape):
    import torch

    x = torch.zeros(shape, device=enc.device, dtype=torch.bfloat16)
    s = torch.cuda.Stream(enc.device)
    s.wait_stream(torch.cuda.current_stream(enc.device))
    with torch.cuda.stream(s), torch.no_grad():
        for _ in range(3):
            enc.model(pixel_values=x)
    torch.cuda.current_stream(enc.device).wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s), torch.no_grad():
        y = enc.model(pixel_values=x).last_hidden_state
    return x, g, y


def measure(fleet, mode, steps, enc, policy="babble"):
    import torch

    from couch.perception.encoder import prep

    n = fleet.n
    act = POLICIES[policy](n, np.random.default_rng(0))
    pool = ThreadPoolExecutor(n)
    obs = fleet.recv()
    pin = torch.empty(obs.shape, dtype=torch.uint8).pin_memory()
    x, g, y = graphed(enc, prep(pin).shape) if mode == "dino" else (None, None, None)
    games = [psutil.Process(sim.proc.proc.pid) for sim in fleet.sims]
    t_send = t_work = t_recv = 0.0
    for t in range(steps + 50):
        if t == 50:
            t_send = t_work = t_recv = 0.0
            psutil.cpu_percent()
            [p.cpu_percent() for p in games]
            c0, t0 = time.process_time(), time.perf_counter()
        a = time.perf_counter()
        fleet.send(act())
        b = time.perf_counter()
        if mode == "jpeg":
            list(pool.map(encode, obs))
        if mode in ("dino", "dino_eager"):
            pin.numpy()[:] = obs
            z = prep(pin.to(enc.device, non_blocking=True))
            if mode == "dino":
                x.copy_(z)
                g.replay()
                cls = y[:, 0]
            else:
                cls = enc(z)[1]
        c = time.perf_counter()
        obs = fleet.recv()
        if mode in ("dino", "dino_eager"):
            cls.float().cpu()
        d = time.perf_counter()
        t_send, t_work, t_recv = t_send + b - a, t_work + c - b, t_recv + d - c
    wall = time.perf_counter() - t0
    return {
        "mode": mode,
        "policy": policy,
        "decisions_per_s": steps * n / wall,
        "step_ms": 1e3 * wall / steps,
        "send_ms": 1e3 * t_send / steps,
        "work_ms": 1e3 * t_work / steps,
        "recv_ms": 1e3 * t_recv / steps,
        "python_cpu_frac": (time.process_time() - c0) / wall,
        "system_cpu_pct": psutil.cpu_percent(),
        "game_cpu_pct": float(np.mean([p.cpu_percent() for p in games])),
        "gpu_util_pct": subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
        ).stdout.split(),
    }


def throughput(args):
    from couch.perception.encoder import Encoder

    out = ROOT / "throughput"
    out.mkdir(parents=True, exist_ok=True)
    enc = Encoder("cuda:0")
    rows = []

    def bench(n, fb, adapters, modes, policy="babble"):
        fleet = Fleet(n, out / "sims", 7, fb, adapters)
        try:
            gpus = gpu_map()
            for mode in modes:
                row = {
                    "n": n,
                    "fb": f"{fb[0]}x{fb[1]}",
                    "frame_hw": list(fleet.frame_hw),
                    "adapters": list(adapters),
                    "render_gpus": gpus,
                }
                row |= measure(fleet, mode, args.steps, enc, policy)
                rows.append(row)
                print(json.dumps(row), flush=True)
        finally:
            fleet.close()

    if args.part in ("all", "grid"):
        for fb in [(320, 240), (240, 180), (160, 120)]:
            for n in [1, 4, 8, 12]:
                bench(n, fb, (args.adapter,), ["bare", "jpeg", "dino", "dino_eager"])
                bench(n, fb, (args.adapter,), ["bare"], "forward")
    if args.part in ("all", "adapters"):
        for adapters in [(0,), (1,), (2,), (0, 2), (1, 2), (0, 1, 2)]:
            bench(12, (320, 240), adapters, ["bare", "dino"])
    if args.part in ("all", "wide"):
        for n in [16, 24, 32]:
            bench(n, (320, 240), (args.adapter,), ["bare", "jpeg", "dino"])
            bench(n, (320, 240), (0, 1, 2), ["bare", "dino"])
    if args.part == "shard":
        out = out / f"shard{args.shard}"
        bench(args.n, (320, 240), (args.adapter,), ["bare", "jpeg", "dino"])
    (out / f"throughput_{args.part}.json").write_text(json.dumps(rows, indent=1))


def free(args):
    if not args.worker:
        adapters = [int(a) for a in args.adapters.split(",")]
        cmd = [sys.executable, __file__, "free", "--worker", "--steps", str(args.steps)]
        procs = [
            subprocess.Popen(
                cmd + ["--shard", str(i), "--adapter", str(adapters[i % len(adapters)])],
                stdout=subprocess.PIPE,
                text=True,
            )
            for i in range(args.n)
        ]
        rates = [float(p.communicate()[0]) for p in procs]
        by = {a: round(sum(r for i, r in enumerate(rates) if adapters[i % len(adapters)] == a)) for a in adapters}
        print(
            json.dumps({"n": args.n, "adapters": adapters, "decisions_per_s": round(sum(rates)), "per_adapter": by}),
            flush=True,
        )
        return
    fleet = Fleet(1, ROOT / "throughput" / "free" / f"sim{args.shard}", 100 + args.shard, adapters=(args.adapter,))
    act = babble_policy(1, np.random.default_rng(args.shard))
    for t in range(args.steps + 50):
        if t == 50:
            t0 = time.perf_counter()
        fleet.step(act())
    print(args.steps / (time.perf_counter() - t0))
    fleet.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["throughput", "baselines", "collect", "report", "free"])
    p.add_argument("--n", type=int, default=12)
    p.add_argument("--episodes", type=int, default=240)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--adapter", type=int, default=2)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--policies", default="random,forward,babble")
    p.add_argument("--part", default="all", choices=["all", "grid", "adapters", "wide", "shard"])
    p.add_argument("--adapters", default="2")
    p.add_argument("--worker", action="store_true")
    p.add_argument("--shard", type=int, default=0)
    args = p.parse_args()
    if args.cmd == "throughput":
        throughput(args)
    if args.cmd == "baselines":
        for policy in args.policies.split(","):
            seed = args.seed + 1000 * POLICY_ID[policy] + 7919 * args.shard
            out = ROOT / "baselines" / policy / f"shard{args.shard}"
            s = run(policy, args.episodes, args.n, out, seed, False, adapters=(args.adapter,))
            print(json.dumps(s), flush=True)
    if args.cmd == "free":
        free(args)
    if args.cmd == "report":
        report(ROOT / "baselines")
        report(ROOT)
    if args.cmd == "collect":
        out = ROOT / "babble" / f"shard{args.shard}"
        print(
            json.dumps(
                run("babble", args.episodes, args.n, out, args.seed + 7919 * args.shard, True, adapters=(args.adapter,))
            ),
            flush=True,
        )


main()
