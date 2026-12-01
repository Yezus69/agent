import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch import adapter
from couch.agent.one import (
    EFF, NMEM, PLACES, STICK, STILL, Cache, load_net, mem_tick, probs, sample, step,
)


def encode_frames(frames):
    blobs = []
    offs = [0]
    for f in frames:
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(f, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        assert ok
        b = buf.tobytes()
        blobs.append(b)
        offs.append(offs[-1] + len(b))
    return np.frombuffer(b"".join(blobs), dtype=np.uint8).copy(), np.array(offs, dtype=np.int64)


class HeldExplorer:
    """Temporally coherent held-action explorer (pure camera turns, runs, walks, jumps, strafes)."""

    def __init__(self, n, game, seed, override_probs, warmup_ticks=120):
        self.n = n
        self.game = game
        self.rng = np.random.default_rng(seed)
        self.override_probs = np.asarray(override_probs, dtype=np.float32)
        self.warmup = warmup_ticks
        self.rem = np.zeros(n, dtype=np.int32)
        self.active = np.zeros(n, dtype=bool)
        nb = 9 if game == "sm64" else 8
        self.pad = np.zeros((n, 1 + nb), dtype=np.uint8)
        self.pad[:, 0] = STILL

    def _sample_one(self):
        nb = self.pad.shape[1] - 1
        p = np.zeros(1 + nb, dtype=np.uint8)
        p[0] = STILL
        mode = self.rng.random()
        outer = [0, 1, 2, 3, 4, 5, 9, 10, 14, 15, 19, 20, 21, 22, 23, 24]
        inner = [6, 7, 8, 11, 13, 16, 17, 18]
        if self.game == "sm64":
            # buttons: A(0), B(1), Z(2), C_LEFT(3), C_RIGHT(4), C_UP(5), C_DOWN(6), START(7), R(8)
            if mode < 0.22:
                # Pure in-place camera rotation (crucial for R845 view-turn vs translation test!)
                p[0] = STILL
                p[1 + (3 if self.rng.random() < 0.5 else 4)] = 1
                dur = int(self.rng.integers(10, 26))
            elif mode < 0.62:
                # Full-tilt run in held direction (often hits walls/alcoves or runs across open ground)
                p[0] = int(self.rng.choice(outer))
                if self.rng.random() < 0.20:
                    p[1 + 0] = 1  # A jump
                dur = int(self.rng.integers(12, 32))
            elif mode < 0.78:
                # Run + camera turn
                p[0] = int(self.rng.choice(outer))
                p[1 + (3 if self.rng.random() < 0.5 else 4)] = 1
                dur = int(self.rng.integers(10, 24))
            elif mode < 0.90:
                # Walk / jump / punch / crouch
                p[0] = int(self.rng.choice(inner + [STILL]))
                btn = int(self.rng.choice([0, 1, 2]))
                p[1 + btn] = 1
                dur = int(self.rng.integers(6, 18))
            else:
                # Stand still
                p[0] = STILL
                dur = int(self.rng.integers(8, 18))
        else:
            # Doom buttons: A(0=fire), B(1=use), Z(2=next_wep), C_LEFT(3=strafeL), C_RIGHT(4=strafeR), C_UP(5), C_DOWN(6), START(7)
            # Stick: up=22/17 (fwd), down=2/7 (back), left=10/11 (turnL), right=14/13 (turnR), diags=20,24,0,4
            if mode < 0.22:
                # Pure in-place yaw turn (no translation)
                p[0] = int(self.rng.choice([10, 14, 11, 13]))
                dur = int(self.rng.integers(8, 22))
            elif mode < 0.55:
                # Forward/backward run (often hits walls or crosses corridors)
                p[0] = int(self.rng.choice([22, 22, 20, 24, 2, 17]))
                if self.rng.random() < 0.35:
                    p[1 + 0] = 1  # fire
                dur = int(self.rng.integers(10, 26))
            elif mode < 0.80:
                # Strafe or strafe-run + fire
                p[0] = int(self.rng.choice([STILL, 22, 20, 24, 10, 14]))
                p[1 + (3 if self.rng.random() < 0.5 else 4)] = 1
                if self.rng.random() < 0.45:
                    p[1 + 0] = 1
                dur = int(self.rng.integers(10, 24))
            elif mode < 0.92:
                # Use / switch weapon / stand & fire
                p[0] = STILL
                p[1 + int(self.rng.choice([0, 1, 2]))] = 1
                dur = int(self.rng.integers(6, 15))
            else:
                p[0] = STILL
                dur = int(self.rng.integers(8, 16))
        return p, dur

    def apply(self, t, base_pad):
        out = base_pad.copy()
        if t < self.warmup:
            return out, np.zeros(self.n, dtype=bool)
        for i in range(self.n):
            if self.rem[i] <= 0:
                if self.rng.random() < self.override_probs[i]:
                    self.pad[i], self.rem[i] = self._sample_one()
                    self.active[i] = True
                else:
                    self.active[i] = False
                    self.rem[i] = int(self.rng.integers(10, 24))
            if self.active[i]:
                out[i] = self.pad[i]
            self.rem[i] -= 1
        return out, self.active.copy()


def collect_sm64(out_dir, n, ticks, seed, ckpt, device, gpus):
    dev = torch.device(device)
    game = adapter.game("sm64")
    run_dir = Path(out_dir) / "sm64"
    run_dir.mkdir(parents=True, exist_ok=True)
    sims = run_dir / "sims"
    saves = game.Saves(sims, n, "runs/core/saves/one-star.sav")
    saves.start()
    env = game.fleet(n, sims, seed, rt=False, gpus=gpus, shards=min(8, n))
    senses = game.Senses(n, dev)
    net, _, _ = load_net(ckpt, dev)
    net.eval()
    gen = torch.Generator(device=dev).manual_seed(seed)
    cache = Cache(net, n, dev, torch.bfloat16)
    mem = torch.zeros(n, NMEM, device=dev)
    nb = len(game.BUTTONS)
    prev_pad = np.tile(np.array([STILL] + [0] * nb, np.uint8), (n, 1))
    hist = np.zeros((n, EFF, nb), np.float32)
    since = np.zeros(n, np.int64)
    start = np.zeros(n, np.int64)
    # Symmetrically assign exploration rates across even/odd bodies so train(even) and test(odd) match!
    override_probs = [0.55 if i < n // 2 else 0.22 for i in range(n)]
    explorer = HeldExplorer(n, "sm64", seed + 777, override_probs, warmup_ticks=140)

    all_frames = []
    all_pads = []
    all_expl = []
    all_first = []
    telem_rows = []
    t0 = time.time()
    try:
        frames = env.initial_frames().copy()
        for t in range(ticks):
            first = env.dones()
            tel = env.telem()
            seen = senses.look(t, frames, first, start)
            tok, sc = seen["tok"], seen["sc"]
            hist = np.concatenate([hist[:, 1:], (prev_pad[:, 1:1 + nb] > 0).astype(np.float32)[:, None, :]], 1)
            pad_t = torch.as_tensor(prev_pad, device=dev)
            sc_t = torch.as_tensor(sc, device=dev)
            first_t = torch.as_tensor(first, device=dev, dtype=torch.bool)
            with torch.no_grad(), torch.autocast(dev.type, torch.bfloat16):
                h, mem, _ = mem_tick(net, step(net, cache, tok, pad_t, sc_t, first_t), mem, first_t)
                lg = net.act(h.float(), torch.as_tensor(hist.reshape(n, -1), device=dev),
                             torch.as_tensor(np.minimum(since, 255), device=dev), pad_t[:, 0], cache.last_prop, sc_t).float()
            pa, sw = sample(lg, gen, net.floor, net.stick_n)
            fresh, pa_np = sw.cpu().numpy(), pa.cpu().numpy()
            one_pad_np = np.where(fresh[:, None], pa_np, prev_pad).astype(np.uint8)
            since = np.where(fresh, 1, since + 1)
            pad, is_expl = explorer.apply(t, one_pad_np)

            all_frames.append(frames)
            all_pads.append(pad.copy())
            all_expl.append(is_expl)
            all_first.append(first.copy())
            telem_rows.append({
                "level": tel["level"].astype(np.int16),
                "pos": np.stack([tel["x"], tel["y"], tel["z"]], 1).astype(np.float32),
                "health": tel["health"].astype(np.int16),
                "action": tel["action"].astype(np.uint32),
                "stars": tel["stars"].astype(np.int16),
                "fvel": tel["fvel"].astype(np.float32) if "fvel" in tel.dtype.names else np.zeros(n, np.float32),
                "face_yaw": tel["face_yaw"].astype(np.int16) if "face_yaw" in tel.dtype.names else np.zeros(n, np.int16),
                "cam_yaw": tel["cam_yaw"].astype(np.int16) if "cam_yaw" in tel.dtype.names else np.zeros(n, np.int16),
            })

            prev_pad = pad
            frames = env.step(pad).copy()
            if (t + 1) % 200 == 0:
                levels = np.unique(tel["level"], return_counts=True)
                print(f"  [SM64] tick {t+1}/{ticks} ({time.time()-t0:.1f}s) levels={dict(zip(levels[0].tolist(), levels[1].tolist()))}", flush=True)
    finally:
        env.close()

    # Save per-body shards so train/test body loading is fast & memory-clean
    frames_arr = np.stack(all_frames, axis=0)  # (T, N, H, W, 3)
    pads_arr = np.stack(all_pads, axis=0)      # (T, N, 10)
    expl_arr = np.stack(all_expl, axis=0)      # (T, N)
    first_arr = np.stack(all_first, axis=0)    # (T, N)
    telem_stacked = {k: np.stack([r[k] for r in telem_rows], axis=0) for k in telem_rows[0]}

    for b in range(n):
        jpg, off = encode_frames(frames_arr[:, b])
        save_dict = {
            "jpg": jpg,
            "off": off,
            "pad": pads_arr[:, b],
            "expl": expl_arr[:, b],
            "first": first_arr[:, b],
            **{f"t_{k}": v[:, b] for k, v in telem_stacked.items()},
        }
        np.savez(run_dir / f"body_{b:02d}.npz", **save_dict)

    summary = {
        "game": "sm64",
        "n_bodies": n,
        "ticks": ticks,
        "seed": seed,
        "level_counts": {int(k): int(v) for k, v in zip(*np.unique(telem_stacked["level"], return_counts=True))},
        "bob_ticks_per_body": [int((telem_stacked["level"][:, b] == 9).sum()) for b in range(n)],
        "elapsed_s": round(time.time() - t0, 1),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("SM64 collection done:", json.dumps(summary), flush=True)


def collect_doom(out_dir, n, ticks, seed):
    game = adapter.game("doom")
    run_dir = Path(out_dir) / "doom"
    run_dir.mkdir(parents=True, exist_ok=True)
    sims = run_dir / "sims"
    env = game.fleet(n, sims, seed, shards=min(8, n))
    nb = len(game.BUTTONS)
    base_pad = np.tile(np.array([STILL] + [0] * nb, np.uint8), (n, 1))
    explorer = HeldExplorer(n, "doom", seed + 999, [1.0] * n, warmup_ticks=0)

    all_frames = []
    all_pads = []
    all_first = []
    telem_rows = []
    t0 = time.time()
    try:
        frames = env.initial_frames().copy()
        for t in range(ticks):
            first = env.dones()
            tel = env.telem()
            pad, _ = explorer.apply(t, base_pad)

            all_frames.append(frames)
            all_pads.append(pad.copy())
            all_first.append(first.copy())
            telem_rows.append({
                "pos": np.stack([tel["x"], tel["y"], tel["z"]], 1).astype(np.float32),
                "vel": np.stack([tel["vx"], tel["vy"], tel["vz"]], 1).astype(np.float32),
                "angle": tel["angle"].astype(np.float32),
                "pitch": tel["pitch"].astype(np.float32),
                "health": tel["health"].astype(np.int32),
                "damage_taken": tel["damage_taken"].astype(np.int32),
                "hits": tel["hits"].astype(np.int32),
                "frags": tel["frags"].astype(np.int32),
                "dead": tel["dead"].astype(np.uint8),
                "foes": tel["foes"].astype(np.uint8),
            })

            frames = env.step(pad).copy()
            if (t + 1) % 200 == 0:
                print(f"  [DOOM] tick {t+1}/{ticks} ({time.time()-t0:.1f}s) mean_foes={tel['foes'].mean():.2f} dead={int(tel['dead'].sum())}", flush=True)
    finally:
        env.close()

    frames_arr = np.stack(all_frames, axis=0)
    pads_arr = np.stack(all_pads, axis=0)
    first_arr = np.stack(all_first, axis=0)
    telem_stacked = {k: np.stack([r[k] for r in telem_rows], axis=0) for k in telem_rows[0]}

    for b in range(n):
        jpg, off = encode_frames(frames_arr[:, b])
        save_dict = {
            "jpg": jpg,
            "off": off,
            "pad": pads_arr[:, b],
            "first": first_arr[:, b],
            **{f"t_{k}": v[:, b] for k, v in telem_stacked.items()},
        }
        np.savez(run_dir / f"body_{b:02d}.npz", **save_dict)

    summary = {
        "game": "doom",
        "n_bodies": n,
        "ticks": ticks,
        "seed": seed,
        "foes_visible_frac": round(float((telem_stacked["foes"] > 0).mean()), 4),
        "dead_frac": round(float((telem_stacked["dead"] > 0).mean()), 4),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("DOOM collection done:", json.dumps(summary), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="runs/lab/H1-backbone/20261201/data")
    p.add_argument("--games", default="sm64,doom")
    p.add_argument("--sm64-bodies", type=int, default=16)
    p.add_argument("--sm64-ticks", type=int, default=1200)
    p.add_argument("--doom-bodies", type=int, default=16)
    p.add_argument("--doom-ticks", type=int, default=600)
    p.add_argument("--ckpt", default="runs/lab/One-v7/20261127/leg3/learn/net_u676624.pt")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--gpus", default="0,1")
    args = p.parse_args()
    gpus = tuple(int(g) for g in args.gpus.split(","))
    for g in args.games.split(","):
        if g == "sm64":
            collect_sm64(args.out, args.sm64_bodies, args.sm64_ticks, 500001, args.ckpt, args.device, gpus)
        elif g == "doom":
            collect_doom(args.out, args.doom_bodies, args.doom_ticks, 600001)


if __name__ == "__main__":
    main()
