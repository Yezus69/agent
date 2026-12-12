"""Collect own-play 3D exploration, encode spatial priors, and train matched GCBC vs Contrastive RL."""

import argparse
import json
import math
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from couch import adapter
from couch.adapter.base import CELLS, RING, STICK, stick_dir
from couch.brain.gcrl import FLIP_STICK, GcrlArm, SpatialGoalNet
from couch.brain.pulses import PulseArm
from couch.brain.tri_eye import GRID_H, GRID_W, TriEye
from scripts.landmark_teacher import response


OUTER = np.array([c for _, c in RING], dtype=np.uint8)
ALL_STICKS = np.arange(CELLS, dtype=np.uint8)


def _stick_soft_matrix(sigma: float = 0.25, peak: float = 0.75) -> torch.Tensor:
    dirs = np.array([stick_dir(c) for c in range(CELLS)], dtype=np.float32)
    xy = dirs[:, :2] * (dirs[:, 2:3] / 2.0)
    dist2 = ((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1)
    neigh = np.exp(-dist2 / (2.0 * sigma * sigma))
    np.fill_diagonal(neigh, 0.0)
    c = STICK["center"]
    # Keep moving cells from smearing onto center, and give center equal peak mass
    neigh[:, c] = 0.0
    neigh[c, :] = 0.0
    inner = [i for i in range(CELLS) if dirs[i, 2] == 1]
    neigh[c, inner] = 1.0
    neigh /= neigh.sum(axis=-1, keepdims=True)
    mat = (1.0 - peak) * neigh
    mat[np.arange(CELLS), np.arange(CELLS)] = peak
    return torch.from_numpy(mat).float()


def _stick_xy_tensor() -> torch.Tensor:
    dirs = np.array([stick_dir(c) for c in range(CELLS)], dtype=np.float32)
    return torch.from_numpy(dirs[:, :2]).float()


def _sample_exploration_pads(n: int, steps: int, buttons: list[str], seed: int, allowed: list[str] | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pads = np.zeros((steps, n, 1 + len(buttons)), dtype=np.uint8)
    pads[:, :, 0] = STICK["center"]
    allow_set = set(allowed) if allowed is not None else set(buttons)
    a_col = 1 + buttons.index("A") if "A" in buttons and "A" in allow_set else None
    b_col = 1 + buttons.index("B") if "B" in buttons and "B" in allow_set else None
    other_cols = [1 + i for i, b in enumerate(buttons) if b in allow_set and b not in ("A", "B", "START")]

    for i in range(n):
        mode = i % 3
        t = 0
        cur_idx = int(rng.integers(len(OUTER)))
        while t < steps:
            if mode == 0:
                dur = int(rng.integers(4, 17))
                stick = int(rng.choice(ALL_STICKS)) if rng.random() < 0.25 else int(OUTER[rng.integers(len(OUTER))])
                p_a, p_b, p_o = 0.20, 0.22, 0.02
            elif mode == 1:
                dur = int(rng.integers(10, 29))
                cur_idx = (cur_idx + int(rng.integers(-3, 4))) % len(OUTER) if rng.random() < 0.65 else int(rng.integers(len(OUTER)))
                stick = int(OUTER[cur_idx])
                p_a, p_b, p_o = 0.16, 0.16, 0.01
            else:
                dur = int(rng.integers(18, 52))
                cur_idx = (cur_idx + int(rng.integers(-2, 3))) % len(OUTER) if rng.random() < 0.55 else int(rng.integers(len(OUTER)))
                stick = int(OUTER[cur_idx])
                p_a, p_b, p_o = 0.14, 0.12, 0.005

            end = min(steps, t + dur)
            if rng.random() < 0.05:
                stick = STICK["center"]
            pads[t:end, i, 0] = stick
            if a_col is not None and rng.random() < p_a:
                pads[t:min(end, t + int(rng.integers(2, 6))), i, a_col] = 1
            elif b_col is not None and rng.random() < p_b:
                pads[t:min(end, t + int(rng.integers(2, 6))), i, b_col] = 1
            elif other_cols and rng.random() < p_o:
                pads[t:min(end, t + int(rng.integers(2, 5))), i, int(rng.choice(other_cols))] = 1
            t = end
    return pads


def collect_round(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    game = adapter.game(args.game)
    ck = torch.load(args.opener, map_location="cpu", weights_only=True)
    buttons = ck["buttons"]
    cols = [0, *(1 + game.BUTTONS.index(b) for b in buttons)]
    a_idx = 1 + game.BUTTONS.index("A") if "A" in game.BUTTONS else None
    b_idx = 1 + game.BUTTONS.index("B") if "B" in game.BUTTONS else None

    total_n = args.episodes
    batch_n = min(args.parallel, total_n)
    steps = args.steps
    rgb = np.lib.format.open_memmap(out / "rgb.npy", mode="w+", dtype=np.uint8, shape=(total_n, steps, 240, 320, 3))
    pads_all = np.zeros((total_n, steps, 1 + len(buttons)), dtype=np.uint8)
    seeds_used, starts_all = [], []
    rng = np.random.default_rng(args.seed)

    actor = None
    goal_keys = []
    if args.policy:
        actor = GcrlArm(str(args.policy), game.BUTTONS, [True] * len(game.BUTTONS), args.device)
        goal_keys = list(actor.goals.keys())

    t0 = time.perf_counter()
    batch_idx = 0
    for offset in range(0, total_n, batch_n):
        n = min(batch_n, total_n - offset)
        batch_seed = int(rng.integers(2**31))
        seeds_used.append(batch_seed)
        plans = _sample_exploration_pads(n, steps, game.BUTTONS, batch_seed + 17, allowed=buttons)
        stall_rng = np.random.default_rng(batch_seed + 31)

        if actor is not None:
            gk = goal_keys[batch_idx % len(goal_keys)]
            actor.set_task(gk)
            actor.reset(n)
            perturb_dur = stall_rng.integers(0, 26, size=n)
            perturb_stick = OUTER[stall_rng.integers(len(OUTER), size=n)]
            eps_rate = 0.25
        else:
            opener = PulseArm(str(args.opener), game.BUTTONS, [True] * len(game.BUTTONS), "cpu")
            opener.reset(n)
            seen = np.zeros((n, opener.policy.recognize.out_features), dtype=bool)
        batch_idx += 1

        env = game.fleet(n, out / f"sims_{offset}", batch_seed, gpus=tuple(args.gpus), shards=1)
        start = np.full(n, -1, dtype=np.int64)
        still_cnt = np.zeros(n, dtype=np.int64)
        small_ring = []
        try:
            frames = env.initial_frames()
            if actor is None:
                sy, sx = (px // bins for px, bins in zip(frames.shape[1:3], opener.size, strict=True))
            for tick in range(args.budget):
                first_b = np.full(n, tick == 0)
                if tick and env.dones().any():
                    dones = env.dones()
                    first_b |= dones
                    if actor is None:
                        seen[dones] = False
                    start[dones] = -1
                    still_cnt[dones] = 0

                if actor is not None:
                    pol_pad = actor.act(frames, first_b)
                    enter = (start < 0) & actor.motion_ready
                    start[enter] = tick
                    ready = (start >= 0) & (tick - start < steps)
                    pad = pol_pad.copy()
                    if ready.any():
                        r_idx = np.flatnonzero(ready)
                        rel = tick - start[r_idx]
                        rgb[offset + r_idx, rel] = frames[r_idx]
                        for i in r_idx:
                            r = int(tick - start[i])
                            if r < int(perturb_dur[i]):
                                chosen = np.zeros(1 + len(game.BUTTONS), dtype=np.uint8)
                                chosen[0] = perturb_stick[i]
                                pad[i] = chosen
                            elif stall_rng.random() < eps_rate:
                                pad[i] = plans[r, i]
                else:
                    pad = opener.act(frames, first_b)
                    issue = (opener.left == opener.span).numpy()
                    if issue.any():
                        with torch.inference_mode():
                            scores = opener.policy(torch.as_tensor(frames[issue, ::sy, ::sx]))[0]
                        seen[np.flatnonzero(issue), scores.argmax(1).numpy()] = True
                    enter = (start < 0) & seen.all(1) & (opener.left.numpy() == 0)
                    start[enter] = tick
                    ready = (start >= 0) & (tick - start >= opener.span) & (tick - start - opener.span < steps)
                    if ready.any():
                        r_idx = np.flatnonzero(ready)
                        rel = tick - start[r_idx] - opener.span
                        rgb[offset + r_idx, rel] = frames[r_idx]
                        pad[r_idx] = plans[rel, r_idx]
                    elif (start >= 0).any():
                        hold = (start >= 0) & (tick - start < opener.span)
                        pad[hold] = 0
                        pad[hold, 0] = STICK["center"]

                small = frames[:, ::8, ::8].astype(np.int16)
                if len(small_ring) >= 4:
                    diff4 = np.abs(small - small_ring[-4]).mean(axis=(1, 2, 3))
                    still_cnt = np.where(ready & (diff4 < 5.5), still_cnt + 1, 0)
                    # Alternating 2-tick press / 2-tick release creates clean rising edges for modal screens
                    stuck = ready & (still_cnt >= 5) & ((still_cnt % 4) < 2)
                    if stuck.any() and a_idx is not None and b_idx is not None:
                        for si in np.flatnonzero(stuck):
                            pad[si, a_idx if ((still_cnt[si] // 4) % 2 == 0) else b_idx] = 1
                small_ring.append(small)
                if len(small_ring) > 5:
                    small_ring.pop(0)

                if ready.any():
                    r_idx = np.flatnonzero(ready)
                    rel = tick - start[r_idx] if actor is not None else tick - start[r_idx] - opener.span
                    pads_all[offset + r_idx, rel] = pad[r_idx][:, cols]

                frames = env.step(pad)
                done_rel = (tick - start) if actor is not None else (tick - start - opener.span)
                if (start >= 0).all() and done_rel.min() >= steps - 1:
                    break
            else:
                raise RuntimeError("did not finish collecting all episodes within budget")
        finally:
            env.close()
        starts_all.extend(start.tolist())
        print(f"collected {offset + n}/{total_n} episodes in {time.perf_counter() - t0:.1f}s", flush=True)

    rgb.flush()
    np.save(out / "pads.npy", pads_all)
    meta = dict(
        game=args.game, opener=str(args.opener), policy=str(args.policy) if args.policy else None,
        seed=args.seed, batch_seeds=seeds_used, episodes=total_n, steps=steps,
        buttons=buttons, starts=starts_all,
    )
    (out / "config.json").write_text(json.dumps(meta, indent=2) + "\n")


def _encode_chunk_to_pca(worker_args):
    gpu, rgb_paths, ep_specs, mu_p, u_p, mu_cls, batch_size, out_file = worker_args
    device = f"cuda:{gpu}"
    eye = TriEye(device=device, batch_size=batch_size, use_vjepa=False, use_cudagraph=True)
    mu_p_t = torch.from_numpy(mu_p).to(device).float()
    u_p_t = torch.from_numpy(u_p).to(device).float()
    mu_cls_t = torch.from_numpy(mu_cls).to(device).float()
    patch_dim = u_p.shape[1]

    rgbs = [np.load(p, mmap_mode="r") for p in rgb_paths]
    steps = rgbs[0].shape[1]
    n_out = len(ep_specs)
    p_out = np.empty((n_out, steps, 300, patch_dim), dtype=np.float16)
    cls_out = np.empty((n_out, steps, 768), dtype=np.float16)
    d_out = np.empty((n_out, steps, 3, GRID_H, GRID_W), dtype=np.float16)

    t0 = time.perf_counter()
    with torch.inference_mode():
        for k, (src_idx, ep_i, do_flip) in enumerate(ep_specs):
            frames = rgbs[src_idx][ep_i]
            for s in range(0, steps, batch_size):
                chunk = frames[s:s + batch_size]
                chunk = np.ascontiguousarray(chunk[:, :, ::-1, :] if do_flip else chunk).copy()
                st = eye.encode_static(chunk)
                dn = st["depth_n"]
                gx = F.pad(dn[:, :, 1:] - dn[:, :, :-1], (0, 1))
                gy = F.pad(dn[:, 1:, :] - dn[:, :-1, :], (0, 0, 0, 1))
                d = torch.stack([dn, gx, gy], dim=1).half()
                p_proj = F.normalize((st["p"].float() - mu_p_t) @ u_p_t, dim=-1).half()
                c_norm = F.normalize(st["cls"].float() - mu_cls_t, dim=-1).half()
                e = s + len(chunk)
                p_out[k, s:e] = p_proj.cpu().numpy()
                cls_out[k, s:e] = c_norm.cpu().numpy()
                d_out[k, s:e] = d.cpu().numpy()
            if (k + 1) % 16 == 0 or k + 1 == n_out:
                print(f"[gpu {gpu}] encoded {k + 1}/{n_out} eps ({time.perf_counter() - t0:.1f}s)", flush=True)
    np.save(f"{out_file}_p.npy", p_out)
    np.save(f"{out_file}_cls.npy", cls_out)
    np.save(f"{out_file}_d.npy", d_out)
    return out_file


def encode_dataset(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    sources = [Path(s) for s in args.sources]
    metas = [json.loads((s / "config.json").read_text()) for s in sources]
    buttons = metas[0]["buttons"]
    steps = metas[0]["steps"]
    flip_map = np.array(FLIP_STICK, dtype=np.uint8)
    cl_col = 1 + buttons.index("C_LEFT") if "C_LEFT" in buttons else None
    cr_col = 1 + buttons.index("C_RIGHT") if "C_RIGHT" in buttons else None

    all_raw, pads_list, fam_ids, is_val_list = [], [], [], []
    fam_counter = 0
    for src_idx, s in enumerate(sources):
        pads_src = np.load(s / "pads.npy")
        n_ep = len(pads_src)
        n_val = max(2, int(round(n_ep * args.val_frac)))
        val_set = set(range(n_ep - n_val, n_ep))
        for ep_i in range(n_ep):
            val_flag = ep_i in val_set
            all_raw.append((src_idx, ep_i, False))
            pads_list.append(pads_src[ep_i])
            fam_ids.append(fam_counter)
            is_val_list.append(val_flag)
            if args.flip:
                all_raw.append((src_idx, ep_i, True))
                pf = pads_src[ep_i].copy()
                pf[:, 0] = flip_map[pf[:, 0]]
                if cl_col is not None and cr_col is not None:
                    pf[:, [cl_col, cr_col]] = pf[:, [cr_col, cl_col]]
                pads_list.append(pf)
                fam_ids.append(fam_counter)
                is_val_list.append(val_flag)
            fam_counter += 1

    t0 = time.perf_counter()
    train_raw = [(s, e, fl) for (s, e, fl), v in zip(all_raw, is_val_list) if not v]
    rng = np.random.default_rng(args.seed)
    rgbs = [np.load(s / "rgb.npy", mmap_mode="r") for s in sources]
    sample_frames = []
    n_pca_frames = min(1024, len(train_raw) * 16)
    for _ in range(n_pca_frames):
        s_i, ep_i, fl = train_raw[int(rng.integers(len(train_raw)))]
        t_i = int(rng.integers(steps))
        fr = rgbs[s_i][ep_i, t_i]
        sample_frames.append(fr[:, ::-1, :].copy() if fl else fr.copy())
    sample_arr = np.stack(sample_frames)

    eye = TriEye(device=f"cuda:{args.gpus[0]}", batch_size=64, use_vjepa=False, use_cudagraph=True)
    ps, cs = [], []
    with torch.inference_mode():
        for s in range(0, len(sample_arr), 64):
            st = eye.encode_static(sample_arr[s:s + 64])
            idx = torch.randperm(300, device=st["p"].device)[:32]
            ps.append(st["p"][:, idx].float().cpu())
            cs.append(st["cls"].float().cpu())
    del eye
    torch.cuda.empty_cache()

    p_mat = torch.cat(ps, dim=0).reshape(-1, 768)
    c_mat = torch.cat(cs, dim=0)
    mu_p = p_mat.mean(0)
    mu_cls = c_mat.mean(0)
    _, svals, vh = torch.linalg.svd(p_mat - mu_p, full_matrices=False)
    u_p = vh[:args.patch_dim].T.contiguous()
    var_exp = float((svals[:args.patch_dim] ** 2).sum() / (svals ** 2).sum())
    print(f"PCA-{args.patch_dim} fitted on {len(sample_arr)} train frames in {time.perf_counter()-t0:.1f}s (var_exp={var_exp:.3f})", flush=True)

    rgb_paths = [str(s / "rgb.npy") for s in sources]
    gpus = args.gpus
    chunks = [all_raw[i::len(gpus)] for i in range(len(gpus))]
    idx_maps = [list(range(i, len(all_raw), len(gpus))) for i in range(len(gpus))]
    shard_jobs = [
        (g, rgb_paths, ch, mu_p.numpy(), u_p.numpy(), mu_cls.numpy(), 64, str(out / f"tmp_g{g}"))
        for g, ch in zip(gpus, chunks) if ch
    ]
    if len(shard_jobs) == 1:
        _encode_chunk_to_pca(shard_jobs[0])
    else:
        with ProcessPoolExecutor(max_workers=len(shard_jobs), mp_context=mp.get_context("spawn")) as pool:
            list(pool.map(_encode_chunk_to_pca, shard_jobs))

    total_eps = len(all_raw)
    p_all = np.lib.format.open_memmap(out / "p.npy", mode="w+", dtype=np.float16, shape=(total_eps, steps, 300, args.patch_dim))
    cls_all = np.lib.format.open_memmap(out / "cls.npy", mode="w+", dtype=np.float16, shape=(total_eps, steps, 768))
    d_all = np.lib.format.open_memmap(out / "d.npy", mode="w+", dtype=np.float16, shape=(total_eps, steps, 3, GRID_H, GRID_W))
    for g, idxs in zip(gpus, idx_maps):
        if not idxs:
            continue
        pref = out / f"tmp_g{g}"
        p_s, c_s, d_s = np.load(f"{pref}_p.npy"), np.load(f"{pref}_cls.npy"), np.load(f"{pref}_d.npy")
        for loc, glob_i in enumerate(idxs):
            p_all[glob_i], cls_all[glob_i], d_all[glob_i] = p_s[loc], c_s[loc], d_s[loc]
        for suf in ("_p.npy", "_cls.npy", "_d.npy"):
            Path(f"{pref}{suf}").unlink()
    p_all.flush()
    cls_all.flush()
    d_all.flush()

    np.save(out / "pads.npy", np.stack(pads_list))
    np.save(out / "fam_ids.npy", np.array(fam_ids, dtype=np.int64))
    np.save(out / "is_val.npy", np.array(is_val_list, dtype=bool))
    torch.save({"mu_p": mu_p, "u_p": u_p, "mu_cls": mu_cls}, out / "pca.pt")
    meta = dict(
        sources=[str(s) for s in sources], opener=metas[0]["opener"], buttons=buttons,
        episodes=total_eps, families=fam_counter, val_episodes=int(sum(is_val_list)),
        steps=steps, patch_dim=args.patch_dim, flip=args.flip, var_exp=var_exp, seed=args.seed,
    )
    (out / "config.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Encoded dataset saved to {out}: {total_eps} eps ({sum(is_val_list)} val), total {time.perf_counter()-t0:.1f}s", flush=True)


@torch.no_grad()
def calibrate_arrival_threshold(p_train: np.ndarray, ep_lens: np.ndarray, train_ids: np.ndarray, fam_ids: np.ndarray, device: torch.device, rng) -> float:
    """Derive alignment-invariant arrival threshold from own training transitions (zero hand-set constants)."""
    near_sims, far_sims = [], []
    for _ in range(4):
        eps = train_ids[rng.integers(len(train_ids), size=64)]
        ts = rng.integers(5, ep_lens[eps] - 5)
        p0 = torch.from_numpy(p_train[eps, ts]).to(device).float()
        p1 = torch.from_numpy(p_train[eps, ts + 2]).to(device).float()
        near_sims.append(torch.bmm(p0, p1.transpose(1, 2)).max(dim=-1).values.mean(dim=-1).cpu())

        eps2 = train_ids[rng.integers(len(train_ids), size=64)]
        diff_fam = fam_ids[eps2] != fam_ids[eps]
        ts2 = rng.integers(0, ep_lens[eps2])
        p2 = torch.from_numpy(p_train[eps2[diff_fam], ts2[diff_fam]]).to(device).float()
        if len(p2):
            far_sims.append(torch.bmm(p0[diff_fam], p2.transpose(1, 2)).max(dim=-1).values.mean(dim=-1).cpu())
    near = torch.cat(near_sims)
    far = torch.cat(far_sims)
    thr = float(0.5 * (torch.quantile(near, 0.15) + torch.quantile(far, 0.95)))
    print(f"Calibrated arrival threshold={thr:.4f} (near q15={float(torch.quantile(near, 0.15)):.4f}, far q95={float(torch.quantile(far, 0.95)):.4f})", flush=True)
    return thr


@torch.no_grad()
def extract_goals(
    eye: TriEye, mu_p: torch.Tensor, u_p: torch.Tensor, mu_cls: torch.Tensor,
    s9_root: Path, arrive_thr: float, single_frame: bool = False,
):
    """Generically extract verified training-only visual goals from recorded S9 metadata (zero per-task strings)."""
    def enc_frames(arr: np.ndarray):
        st = eye.encode_static(np.ascontiguousarray(arr).copy())
        dn = st["depth_n"]
        gx = F.pad(dn[:, :, 1:] - dn[:, :, :-1], (0, 1))
        gy = F.pad(dn[:, 1:, :] - dn[:, :-1, :], (0, 0, 0, 1))
        d = torch.stack([dn, gx, gy], dim=1).float()
        p = F.normalize((st["p"].float() - mu_p) @ u_p, dim=-1)
        cls = F.normalize(st["cls"].float() - mu_cls, dim=-1)
        return p.cpu(), d.cpu(), cls.cpu()

    goals = {}
    frozen_cfg = json.loads((s9_root / "frozen" / "config.json").read_text())
    practice_dir = Path(frozen_cfg["practice"])
    for k, (task_name, info) in enumerate(frozen_cfg["tasks"].items()):
        if info.get("rejected"):
            continue
        attempts = info.get("attempts", {})
        chosen_seq = None
        for fam_key, subdir in (("reach", f"reach{k}"), ("fan", f"fan{k}_1")):
            wins = attempts.get(fam_key, {}).get("wins", [])
            if wins and (practice_dir / subdir / "rgb.npy").exists():
                rgb = np.load(practice_dir / subdir / "rgb.npy", mmap_mode="r")
                chosen_seq = rgb[:, wins[0]]
                break
        if chosen_seq is None:
            continue
        if single_frame or len(chosen_seq) < 40:
            frames = chosen_seq[-1:]
        else:
            # Approach pre-goal (~25 ticks before completion) + final verified outcome frame
            frames = np.stack([chosen_seq[-25], chosen_seq[-1]], axis=0)
        p, d, cls = enc_frames(frames)
        goals[task_name] = {"p": p, "d": d, "cls": cls, "arrive": arrive_thr, "source": f"{practice_dir}/{subdir}", "k_stages": len(frames)}

    replay_cfg_path = s9_root / "replay_plan" / "config.json"
    if replay_cfg_path.exists():
        rcfg = json.loads(replay_cfg_path.read_text())
        task_name = rcfg["goal"]["task"]
        step_dir = Path(rcfg["practice"]) / str(len(rcfg["selected"]) - 2)
        sel = json.loads((step_dir / "selection.json").read_text())
        fol = response(step_dir / "follow")
        if fol.get("achieved") is True:
            rgb_seq = np.load(step_dir / "rgb.npy", mmap_mode="r")[:, sel["index"]]
            if single_frame:
                p, d, cls = enc_frames(rgb_seq[-1:])
                goals[task_name] = {"p": p, "d": d, "cls": cls, "arrive": arrive_thr, "source": str(step_dir), "k_stages": 1}
            else:
                # Purely visual dissimilarity sparsification (zero clocks)
                p_seq, d_seq, c_seq = enc_frames(rgb_seq[10::10])
                chosen_idx = []
                anchor_p = p_seq[0]
                for i in range(1, len(p_seq) - 1):
                    sim = float(torch.matmul(p_seq[i], anchor_p.T).max(dim=-1).values.mean())
                    if sim < arrive_thr * 0.85:
                        chosen_idx.append(i)
                        anchor_p = p_seq[i]
                if len(chosen_idx) > 3:
                    picks = np.linspace(0, len(chosen_idx) - 1, 3, dtype=int).tolist()
                    chosen_idx = [chosen_idx[j] for j in picks]
                chosen_idx.append(len(p_seq) - 1)
                goals[task_name] = {
                    "p": p_seq[chosen_idx], "d": d_seq[chosen_idx], "cls": c_seq[chosen_idx],
                    "arrive": arrive_thr, "source": str(step_dir), "k_stages": len(chosen_idx),
                }
    print("Extracted verified training-only goals:", {k: v["k_stages"] for k, v in goals.items()}, flush=True)
    return goals


def _build_switch_index(pads: np.ndarray, ep_lens: np.ndarray, ep_ids: np.ndarray, min_t: int):
    sw_eps, sw_ts = [], []
    for ep in ep_ids:
        max_t = int(ep_lens[ep]) - 3
        if max_t <= 1:
            continue
        ts_list = [np.array([0], dtype=np.int64)]
        start_t = max(1, min_t)
        diff = (pads[ep, start_t:max_t] != pads[ep, start_t - 1:max_t - 1]).any(axis=-1)
        ts = np.flatnonzero(diff) + start_t
        if len(ts):
            ts_list.append(ts.astype(np.int64))
        all_ts = np.concatenate(ts_list)
        sw_eps.append(np.full(len(all_ts), ep, dtype=np.int64))
        sw_ts.append(all_ts)
    return np.concatenate(sw_eps), np.concatenate(sw_ts)


def _sample_batch(
    p, d, cls, pads, ep_lens, fam_ids, ep_ids, sw_eps, sw_ts,
    batch_size, seq_len, gamma, max_k, n_hard, switch_frac, rng, device,
):
    b = batch_size
    n_start = max(1, b // 8)
    n_sw = int(round((b - n_start) * switch_frac))
    n_uni = b - n_start - n_sw

    eps_st = ep_ids[rng.integers(len(ep_ids), size=n_start)]
    ts_st = rng.integers(0, np.minimum(seq_len, ep_lens[eps_st] - 3))

    if n_sw > 0 and len(sw_eps) > 0:
        pick = rng.integers(len(sw_eps), size=n_sw)
        eps_sw, ts_sw = sw_eps[pick], sw_ts[pick]
    else:
        n_uni += n_sw
        eps_sw = ts_sw = np.empty(0, dtype=np.int64)

    eps_u = ep_ids[rng.integers(len(ep_ids), size=n_uni)]
    ts_u = rng.integers(0, ep_lens[eps_u] - 3)
    eps = np.concatenate([eps_st, eps_sw, eps_u])
    ts = np.concatenate([ts_st, ts_sw, ts_u])
    lens = ep_lens[eps]

    k_geom = rng.geometric(1.0 - gamma, size=b)
    k_unif = rng.integers(2, max_k + 1, size=b)
    use_unif = rng.random(b) < 0.5
    ks = np.where(use_unif, k_unif, k_geom)
    ks = np.clip(ks, 2, np.minimum(max_k, lens - 1 - ts))
    g_ts = ts + ks

    t_idx_ext = np.clip(ts[:, None] - np.arange(seq_len, -1, -1)[None, :], 0, lens[:, None] - 1)
    ep_exp = eps[:, None]
    d_ext = torch.from_numpy(d[ep_exp, t_idx_ext]).to(device, non_blocking=True).float()
    d_seq = d_ext[:, 1:]
    dd_seq = d_ext[:, 1:, :1] - d_ext[:, :-1, :1]

    t_idx = t_idx_ext[:, 1:]
    p_seq = torch.from_numpy(p[ep_exp, t_idx]).to(device, non_blocking=True).float()
    c_seq = torch.from_numpy(cls[ep_exp, t_idx]).to(device, non_blocking=True).float()

    p_g = torch.from_numpy(p[eps, g_ts]).to(device, non_blocking=True).float()
    d_g = torch.from_numpy(d[eps, g_ts]).to(device, non_blocking=True).float()
    c_g = torch.from_numpy(cls[eps, g_ts]).to(device, non_blocking=True).float()

    pad_t = torch.from_numpy(pads[eps, ts]).to(device, non_blocking=True)
    pad_prev = torch.from_numpy(pads[eps, np.maximum(0, ts - 1)]).to(device, non_blocking=True)
    stick = pad_t[:, 0].long()
    btns = pad_t[:, 1:].float()
    switched = ((pad_t != pad_prev).any(1) | torch.from_numpy(ts == 0).to(device)).float()
    fams = torch.from_numpy(fam_ids[eps]).to(device, non_blocking=True)

    hard_ts = np.empty((b, n_hard), dtype=np.int64)
    hard_valid = np.ones((b, n_hard), dtype=bool)
    for h_i in range(n_hard):
        if h_i < n_hard // 2:
            back = rng.integers(max(24, max_k // 4), max(40, max_k), size=b)
            cand = ts - back
            ok = cand >= 0
            cand = np.clip(cand, 0, lens - 1)
            hard_ts[:, h_i] = cand
            hard_valid[:, h_i] = ok
        else:
            cand = rng.integers(0, lens)
            bad = (cand >= ts - 12) & (cand <= ts + max_k)
            for _ in range(4):
                if not bad.any():
                    break
                cand[bad] = rng.integers(0, lens[bad])
                bad = (cand >= ts - 12) & (cand <= ts + max_k)
            hard_ts[:, h_i] = cand
            hard_valid[:, h_i] = ~bad
    ep_h = np.repeat(eps[:, None], n_hard, axis=1)
    p_h = torch.from_numpy(p[ep_h, hard_ts]).to(device, non_blocking=True).float()
    d_h = torch.from_numpy(d[ep_h, hard_ts]).to(device, non_blocking=True).float()
    c_h = torch.from_numpy(cls[ep_h, hard_ts]).to(device, non_blocking=True).float()
    hv = torch.from_numpy(hard_valid).to(device, non_blocking=True)
    hv &= ((c_h * c_g.unsqueeze(1)).sum(-1) < 0.96)

    return p_seq, d_seq, dd_seq, c_seq, p_g, d_g, c_g, stick, btns, switched, fams, p_h, d_h, c_h, hv


@torch.no_grad()
def evaluate_val(net, p, d, cls, pads, ep_lens, fam_ids, val_ids, sw_eps, sw_ts, seq_len, gamma, max_k, device, rng):
    net.eval()
    sxy = _stick_xy_tensor().to(device)
    accs, swap_accs, q_rank_accs, q_hard_accs, btn_f1s = [], [], [], [], []
    cos_list, swap_cos_list = [], []
    low_ov_accs, high_ov_accs, sw_accs = [], [], []
    for _ in range(16):
        p_seq, d_seq, dd_seq, c_seq, p_g, d_g, c_g, stick, btns, switched, _, p_h, d_h, c_h, hv = _sample_batch(
            p, d, cls, pads, ep_lens, fam_ids, val_ids, sw_eps, sw_ts, 128, seq_len, gamma, max_k, 4, 0.5, rng, device
        )
        z = net.encode_seq(p_seq, d_seq, dd_seq, c_seq)[:, -1]
        psi_g = net.encode_goal(p_g, d_g, c_g)
        s_log, b_log, rev_sum = net.act_logits(z, p_seq[:, -1], d_seq[:, -1], dd_seq[:, -1], p_g, d_g, psi_g)
        pred_s = s_log.argmax(-1)
        correct = (pred_s == stick).float()
        accs.append(float(correct.mean()))
        non_c = stick != STICK["center"]
        if non_c.any():
            cos_list.append(float((sxy[pred_s[non_c]] * sxy[stick[non_c]]).sum(-1).mean()))
        if (switched > 0).any():
            sw_accs.append(float(correct[switched > 0].mean()))
        med_ov = rev_sum[:, 1].median()
        low_m = rev_sum[:, 1] < med_ov
        if low_m.any():
            low_ov_accs.append(float(correct[low_m].mean()))
        if (~low_m).any():
            high_ov_accs.append(float(correct[~low_m].mean()))

        perm = torch.roll(torch.arange(len(stick), device=device), 1)
        s_swap, _, _ = net.act_logits(z, p_seq[:, -1], d_seq[:, -1], dd_seq[:, -1], p_g[perm], d_g[perm], psi_g[perm])
        pred_sw = s_swap.argmax(-1)
        swap_accs.append(float((pred_sw == stick).float().mean()))
        if non_c.any():
            swap_cos_list.append(float((sxy[pred_sw[non_c]] * sxy[stick[non_c]]).sum(-1).mean()))

        q_all = net.q_all_sticks(z, btns, psi_g)
        q_exec = q_all.gather(1, stick.unsqueeze(1)).squeeze(1)
        rand_s = (stick + torch.randint(1, CELLS, stick.shape, device=device)) % CELLS
        q_rand = q_all.gather(1, rand_s.unsqueeze(1)).squeeze(1)
        q_rank_accs.append(float((q_exec > q_rand).float().mean()))

        phi_sa, scale = net.q_emb(z, stick, btns)
        b_sz, nh = p_h.shape[:2]
        psi_h = net.encode_goal(p_h.reshape(b_sz * nh, 300, -1), d_h.reshape(b_sz * nh, 3, GRID_H, GRID_W), c_h.reshape(b_sz * nh, -1)).reshape(b_sz, nh, -1)
        q_pos = (phi_sa * psi_g).sum(-1) * scale + net.q_bias
        q_hard = (phi_sa.unsqueeze(1) * psi_h).sum(-1) * scale + net.q_bias
        if hv.any():
            q_hard_accs.append(float((q_pos.unsqueeze(1) > q_hard)[hv].float().mean()))

        pred_b = (torch.sigmoid(b_log) >= 0.5).float()
        tp = (pred_b * btns).sum()
        denom = pred_b.sum() + btns.sum()
        btn_f1s.append(float((2 * tp / denom).item()) if denom > 0 else 1.0)
    net.train()
    return dict(
        val_stick_acc=round(float(np.mean(accs)), 4),
        val_cos=round(float(np.mean(cos_list)) if cos_list else 0.0, 4),
        val_cos_gap=round(float(np.mean(cos_list) - np.mean(swap_cos_list)) if cos_list else 0.0, 4),
        val_sw_acc=round(float(np.mean(sw_accs)) if sw_accs else 0.0, 4),
        val_low_ov_acc=round(float(np.mean(low_ov_accs)) if low_ov_accs else 0.0, 4),
        val_high_ov_acc=round(float(np.mean(high_ov_accs)) if high_ov_accs else 0.0, 4),
        val_swap_acc=round(float(np.mean(swap_accs)), 4),
        val_goal_gap=round(float(np.mean(accs) - np.mean(swap_accs)), 4),
        val_q_act_acc=round(float(np.mean(q_rank_accs)), 4),
        val_q_hard_acc=round(float(np.mean(q_hard_accs)) if q_hard_accs else 0.0, 4),
        val_btn_f1=round(float(np.mean(btn_f1s)), 4),
    )


def train_model(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    ds = Path(args.dataset)
    meta = json.loads((ds / "config.json").read_text())
    pca = torch.load(ds / "pca.pt", map_location="cpu", weights_only=True)
    # Keep mmap_mode='r' if very large, else fast in-RAM array (<16 GB)
    p_bytes = (ds / "p.npy").stat().st_size
    mm = "r" if p_bytes > 32 * 1024**3 else None
    p = np.load(ds / "p.npy", mmap_mode=mm)
    d = np.load(ds / "d.npy", mmap_mode=mm)
    cls = np.load(ds / "cls.npy", mmap_mode=mm)
    pads = np.load(ds / "pads.npy")
    ep_lens = np.load(ds / "ep_lens.npy") if (ds / "ep_lens.npy").exists() else np.full(len(pads), pads.shape[1], dtype=np.int64)
    fam_ids = np.load(ds / "fam_ids.npy")
    is_val = np.load(ds / "is_val.npy")

    train_ids = np.flatnonzero(~is_val)
    val_ids = np.flatnonzero(is_val)
    tr_sw_eps, tr_sw_ts = _build_switch_index(pads, ep_lens, train_ids, 0)
    va_sw_eps, va_sw_ts = _build_switch_index(pads, ep_lens, val_ids, 0)

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    val_rng = np.random.default_rng(args.seed + 999)

    net = SpatialGoalNet(meta["patch_dim"], len(meta["buttons"]), hidden=args.hidden).to(device)
    net.mu_p.copy_(pca["mu_p"].to(device))
    net.u_p.copy_(pca["u_p"].to(device))
    net.mu_cls.copy_(pca["mu_cls"].to(device))

    # Empirical behavior stick distribution pi_beta strictly from valid train ticks
    counts = np.ones(CELLS, dtype=np.float64)
    for ep in train_ids:
        counts += np.bincount(pads[ep, :ep_lens[ep], 0], minlength=CELLS)
    log_pi_beta = torch.from_numpy(np.log(counts / counts.sum())).float().to(device)
    net.log_pi_beta.copy_(log_pi_beta)

    arrive_thr = calibrate_arrival_threshold(p, ep_lens, train_ids, fam_ids, device, rng)
    eye = TriEye(device=device, batch_size=16, use_vjepa=False, use_cudagraph=False)
    goals = extract_goals(eye, pca["mu_p"].to(device), pca["u_p"].to(device), pca["mu_cls"].to(device), Path(args.s9_root), arrive_thr, single_frame=args.single_frame_goals)
    del eye
    torch.cuda.empty_cache()

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.1)
    opener_ck = torch.load(meta["opener"], map_location="cpu", weights_only=True)
    soft_mat = _stick_soft_matrix(sigma=0.25, peak=0.75).to(device)

    history = []
    best_score = -1.0
    t0 = time.perf_counter()
    ar = torch.arange(args.batch, device=device)

    for step in range(1, args.steps + 1):
        p_seq, d_seq, dd_seq, c_seq, p_g, d_g, c_g, stick, btns, switched, fams, p_h, d_h, c_h, hv = _sample_batch(
            p, d, cls, pads, ep_lens, fam_ids, train_ids, tr_sw_eps, tr_sw_ts,
            args.batch, args.seq_len, args.gamma, args.max_k, 4, 0.5, rng, device,
        )
        z = net.encode_seq(p_seq, d_seq, dd_seq, c_seq)[:, -1]
        psi_g = net.encode_goal(p_g, d_g, c_g)

        s_log, b_log, _ = net.act_logits(z, p_seq[:, -1], d_seq[:, -1], dd_seq[:, -1], p_g, d_g, psi_g)
        ce_per = -(soft_mat[stick] * F.log_softmax(s_log, dim=-1)).sum(dim=-1)
        bce_per = F.binary_cross_entropy_with_logits(b_log, btns, reduction="none").sum(dim=-1)
        sw_boost = 1.0 + 2.0 * switched

        # Unconditional marginal action prior pi(a | z, null) with IDENTICAL sw_boost weighting
        # so when goal carries zero info, log pi(a|z,g) - log pi(a|z,null) == 0 exactly!
        if args.cfg_w > 0.0:
            m_u = args.batch // 4
            s_log0, b_log0, _ = net.act_logits(z[:m_u].detach(), p_seq[:m_u, -1], d_seq[:m_u, -1], dd_seq[:m_u, -1], None, None, None)
            ce0 = -(soft_mat[stick[:m_u]] * F.log_softmax(s_log0, dim=-1)).sum(dim=-1)
            bce0 = F.binary_cross_entropy_with_logits(b_log0, btns[:m_u], reduction="none").sum(dim=-1)
            l_uncond = 0.25 * ((ce0 + bce0) * sw_boost[:m_u]).mean()
        else:
            l_uncond = 0.0

        l_q_val = l_v_val = pos_frac = stitch_frac = 0.0
        if args.mode == "gcbc":
            l_act = ((ce_per + bce_per) * sw_boost).mean() + l_uncond
            loss = l_act
        else:
            # Unified Q -> V = logsumexp(Q + log_pi_beta) across all 41 sticks
            phi_all, scale = net.q_all_sticks_emb(z, btns)  # (B, 41, H)
            q_mat_all = torch.einsum("bah,gh->bag", phi_all, psi_g) * scale + net.q_bias  # (B, 41, B)
            q_exec_mat = q_mat_all[ar, stick, :]  # (B, B)
            v_mat = torch.logsumexp(q_mat_all + net.log_pi_beta[None, :, None], dim=1)  # (B, B)

            b_sz, nh = p_h.shape[:2]
            psi_h = net.encode_goal(
                p_h.reshape(b_sz * nh, 300, -1), d_h.reshape(b_sz * nh, 3, GRID_H, GRID_W), c_h.reshape(b_sz * nh, -1)
            ).reshape(b_sz, nh, -1)
            q_all_hard = torch.einsum("bah,bnh->ban", phi_all, psi_h) * scale + net.q_bias
            q_hard = q_all_hard[ar, stick, :]
            v_hard = torch.logsumexp(q_all_hard + net.log_pi_beta[None, :, None], dim=1)

            q_pos = q_exec_mat.diag()
            v_pos = v_mat.diag()

            # Mask same-family & flip-twin pairs + near-identical stuck frames out of negatives
            cross_mask = fams[:, None] != fams[None, :]
            sim_mask = (c_g @ c_g.T) < 0.96
            neg_valid = torch.cat([cross_mask & sim_mask, hv], dim=1)
            q_neg_all = torch.cat([q_exec_mat, q_hard], dim=1)
            v_neg_all = torch.cat([v_mat, v_hard], dim=1)

            l_q_pos = F.binary_cross_entropy_with_logits(q_pos, torch.ones_like(q_pos))
            l_q_neg = F.binary_cross_entropy_with_logits(q_neg_all[neg_valid], torch.zeros_like(q_neg_all[neg_valid]))
            l_v_pos = F.binary_cross_entropy_with_logits(v_pos, torch.ones_like(v_pos))
            l_v_neg = F.binary_cross_entropy_with_logits(v_neg_all[neg_valid], torch.zeros_like(v_neg_all[neg_valid]))
            l_q = 0.5 * (l_q_pos + l_q_neg)
            l_v = 0.5 * (l_v_pos + l_v_neg)
            l_q_val, l_v_val = float(l_q.item()), float(l_v.item())

            if args.mode == "gcbc_aux" or step <= args.critic_warmup:
                l_act = ((ce_per + bce_per) * sw_boost).mean()
                pos_frac = 1.0
            else:
                adv_hi = (q_pos - v_pos).detach()
                adv_scale = adv_hi.std().clamp_min(0.25)
                pos_mask = (adv_hi > 0.0).float()
                pos_frac = float(pos_mask.mean().item())
                w_hi = pos_mask * torch.exp((adv_hi / (adv_scale * args.beta)).clamp(max=3.0)) * sw_boost
                l_hi = ((ce_per + bce_per) * w_hi).mean() / w_hi.mean().clamp_min(1e-3)

                # Cross-goal CRL stitching: find highest-advantage reachable cross-family goal g_j for each (z_i, a_i)
                adv_mat = (q_exec_mat - v_mat).detach()
                score_cross = adv_mat.masked_fill(~(cross_mask & (q_exec_mat.detach() > 0.0)), -1e9)
                best_j = score_cross.argmax(dim=1)
                adv_st = adv_mat[ar, best_j]
                q_st = q_exec_mat.detach()[ar, best_j]
                st_mask = (cross_mask[ar, best_j] & (adv_st > 0.1) & (q_st > 0.0)).float()
                stitch_frac = float(st_mask.mean().item())
                if st_mask.sum() > 0:
                    s_st, b_st, _ = net.act_logits(
                        z.detach(), p_seq[:, -1], d_seq[:, -1], dd_seq[:, -1], p_g[best_j], d_g[best_j], psi_g[best_j].detach()
                    )
                    ce_st = -(soft_mat[stick] * F.log_softmax(s_st, dim=-1)).sum(dim=-1)
                    bce_st = F.binary_cross_entropy_with_logits(b_st, btns, reduction="none").sum(dim=-1)
                    w_st = st_mask * torch.exp((adv_st / (adv_scale * args.beta)).clamp(max=3.0)) * sw_boost
                    l_st = ((ce_st + bce_st) * w_st).mean() / w_st.mean().clamp_min(1e-3)
                else:
                    l_st = torch.tensor(0.0, device=device)
                l_act = l_hi + args.stitch_weight * l_st
            loss = l_q + l_v + l_act + l_uncond

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        sched.step()

        if step % args.eval_every == 0 or step == args.steps:
            metrics = evaluate_val(net, p, d, cls, pads, ep_lens, fam_ids, val_ids, va_sw_eps, va_sw_ts, args.seq_len, args.gamma, args.max_k, device, val_rng)
            row = dict(
                step=step, elapsed_s=round(time.perf_counter() - t0, 1),
                loss=round(float(loss.item()), 4), l_q=round(l_q_val, 4), l_v=round(l_v_val, 4),
                pos_frac=round(pos_frac, 3), stitch_frac=round(stitch_frac, 3), **metrics,
            )
            history.append(row)
            print(json.dumps(row), flush=True)
            # Identical selection criterion across ALL arms (zero selection bias)
            score = metrics["val_cos"] + 0.5 * metrics["val_cos_gap"] + 0.5 * metrics["val_stick_acc"]
            if score >= best_score:
                best_score = score
                save_ckpt(out / "best.pt", opener_ck, net, meta, goals, args)

    save_ckpt(out / "latest.pt", opener_ck, net, meta, goals, args)
    (out / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    (out / "config.json").write_text(json.dumps(vars(args) | dict(dataset_meta=meta, arrive_thr=arrive_thr), default=str, indent=2) + "\n")


def save_ckpt(path: Path, opener_ck: dict, net: SpatialGoalNet, meta: dict, goals: dict, args):
    payload = dict(opener_ck)
    payload["gcrl"] = dict(
        mode=args.mode,
        patch_dim=meta["patch_dim"],
        hidden=args.hidden,
        seq_len=args.seq_len,
        q_alpha=args.q_alpha if args.mode == "crl" else 0.0,
        cfg_w=args.cfg_w,
        btn_thresh=0.5,
        weights={k: v.detach().cpu() for k, v in net.state_dict().items()},
    )
    payload["goals"] = goals
    torch.save(payload, path)
    if path.name == "best.pt":
        k1_goals = {
            name: dict(g, p=g["p"][-1:], d=g["d"][-1:], cls=g["cls"][-1:], k_stages=1)
            for name, g in goals.items()
        }
        torch.save(payload | {"goals": k1_goals}, path.with_name("best_k1.pt"))
        if args.cfg_w > 0.0:
            nocfg = dict(payload, gcrl=dict(payload["gcrl"], cfg_w=0.0))
            torch.save(nocfg, path.with_name("best_nocfg.pt"))


def _encode_varlen_worker(worker_args):
    gpu, items, max_t, mu_p, u_p, mu_cls, batch_size, out_file = worker_args
    device = f"cuda:{gpu}"
    eye = TriEye(device=device, batch_size=batch_size, use_vjepa=False, use_cudagraph=True)
    mu_p_t = torch.from_numpy(mu_p).to(device).float()
    u_p_t = torch.from_numpy(u_p).to(device).float()
    mu_cls_t = torch.from_numpy(mu_cls).to(device).float()
    patch_dim = u_p.shape[1]

    n_out = len(items)
    p_out = np.zeros((n_out, max_t, 300, patch_dim), dtype=np.float16)
    cls_out = np.zeros((n_out, max_t, 768), dtype=np.float16)
    d_out = np.zeros((n_out, max_t, 3, GRID_H, GRID_W), dtype=np.float16)
    cache = {}
    t0 = time.perf_counter()
    with torch.inference_mode():
        for k, (rgb_path, col_i, start_t, do_flip) in enumerate(items):
            if rgb_path not in cache:
                cache[rgb_path] = np.load(rgb_path, mmap_mode="r")
            frames = cache[rgb_path][start_t:, col_i]  # (L, H, W, 3)
            L = min(max_t, len(frames))
            for s in range(0, L, batch_size):
                chunk = frames[s:min(L, s + batch_size)]
                chunk = np.ascontiguousarray(chunk[:, :, ::-1, :] if do_flip else chunk).copy()
                st = eye.encode_static(chunk)
                dn = st["depth_n"]
                gx = F.pad(dn[:, :, 1:] - dn[:, :, :-1], (0, 1))
                gy = F.pad(dn[:, 1:, :] - dn[:, :-1, :], (0, 0, 0, 1))
                d = torch.stack([dn, gx, gy], dim=1).half()
                p_proj = F.normalize((st["p"].float() - mu_p_t) @ u_p_t, dim=-1).half()
                c_norm = F.normalize(st["cls"].float() - mu_cls_t, dim=-1).half()
                e = s + len(chunk)
                p_out[k, s:e] = p_proj.cpu().numpy()
                cls_out[k, s:e] = c_norm.cpu().numpy()
                d_out[k, s:e] = d.cpu().numpy()
            if (k + 1) % 32 == 0 or k + 1 == n_out:
                print(f"[gpu {gpu}] encoded {k + 1}/{n_out} s9 train eps ({time.perf_counter()-t0:.1f}s)", flush=True)
    np.save(f"{out_file}_p.npy", p_out)
    np.save(f"{out_file}_cls.npy", cls_out)
    np.save(f"{out_file}_d.npy", d_out)
    return out_file


def append_s9_training(args):
    """Append training-only S9 episodes (generically read from metadata, zero exam data) using base dataset PCA."""
    base = Path(args.base)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    bmeta = json.loads((base / "config.json").read_text())
    pca = torch.load(base / "pca.pt", map_location="cpu", weights_only=True)
    buttons = bmeta["buttons"]
    game = adapter.game("sm64")
    cols = [0, *(1 + game.BUTTONS.index(b) for b in buttons)]
    span = torch.load(bmeta["opener"], map_location="cpu", weights_only=True)["access"]["span"]
    flip_map = np.array(FLIP_STICK, dtype=np.uint8)
    cl_col = 1 + buttons.index("C_LEFT") if "C_LEFT" in buttons else None
    cr_col = 1 + buttons.index("C_RIGHT") if "C_RIGHT" in buttons else None

    s9 = Path(args.s9_root)
    fcfg = json.loads((s9 / "frozen" / "config.json").read_text())
    pdir = Path(fcfg["practice"])
    folders = []
    for k, (_, info) in enumerate(fcfg["tasks"].items()):
        if info.get("rejected"):
            continue
        for fam_key, sd in (("reach", f"reach{k}"), ("fan", f"fan{k}_1")):
            if info.get("attempts", {}).get(fam_key, {}).get("wins") and (pdir / sd / "rgb.npy").exists():
                folders.append(pdir / sd)
    rcfg_p = s9 / "replay_plan" / "config.json"
    if rcfg_p.exists():
        rcfg = json.loads(rcfg_p.read_text())
        cdir = Path(rcfg["practice"]) / str(len(rcfg["selected"]) - 2)
        if (cdir / "rgb.npy").exists():
            folders.append(cdir)

    max_t = bmeta["steps"]
    items, new_pads, new_lens, new_fams = [], [], [], []
    next_fam = int(bmeta["families"])
    for d_path in folders:
        pl = np.load(d_path / "plans.npy")  # (T, N, 10)
        L = min(max_t, pl.shape[0] - span)
        folder_fam = next_fam
        next_fam += 1
        for col_i in range(pl.shape[1]):
            pad_ep = np.zeros((max_t, len(cols)), dtype=np.uint8)
            pad_ep[:, 0] = STICK["center"]
            pad_ep[:L] = pl[span:span + L, col_i][:, cols]
            items.append((str(d_path / "rgb.npy"), col_i, span, False))
            new_pads.append(pad_ep)
            new_lens.append(L)
            new_fams.append(folder_fam)
            if args.flip:
                pf = pad_ep.copy()
                pf[:L, 0] = flip_map[pf[:L, 0]]
                if cl_col is not None and cr_col is not None:
                    pf[:L, [cl_col, cr_col]] = pf[:L, [cr_col, cl_col]]
                items.append((str(d_path / "rgb.npy"), col_i, span, True))
                new_pads.append(pf)
                new_lens.append(L)
                new_fams.append(folder_fam)

    gpus = args.gpus
    chunks = [items[i::len(gpus)] for i in range(len(gpus))]
    idx_maps = [list(range(i, len(items), len(gpus))) for i in range(len(gpus))]
    jobs = [
        (g, ch, max_t, pca["mu_p"].numpy(), pca["u_p"].numpy(), pca["mu_cls"].numpy(), 64, str(out / f"tmp_s9_g{g}"))
        for g, ch in zip(gpus, chunks) if ch
    ]
    if len(jobs) == 1:
        _encode_varlen_worker(jobs[0])
    else:
        with ProcessPoolExecutor(max_workers=len(jobs), mp_context=mp.get_context("spawn")) as pool:
            list(pool.map(_encode_varlen_worker, jobs))

    p_b = np.load(base / "p.npy", mmap_mode="r")
    c_b = np.load(base / "cls.npy", mmap_mode="r")
    d_b = np.load(base / "d.npy", mmap_mode="r")
    pads_b = np.load(base / "pads.npy")
    fams_b = np.load(base / "fam_ids.npy")
    val_b = np.load(base / "is_val.npy")
    lens_b = np.load(base / "ep_lens.npy") if (base / "ep_lens.npy").exists() else np.full(len(pads_b), max_t, dtype=np.int64)

    n_b, n_new = len(pads_b), len(items)
    total = n_b + n_new
    p_all = np.lib.format.open_memmap(out / "p.npy", mode="w+", dtype=np.float16, shape=(total, max_t, 300, bmeta["patch_dim"]))
    c_all = np.lib.format.open_memmap(out / "cls.npy", mode="w+", dtype=np.float16, shape=(total, max_t, 768))
    d_all = np.lib.format.open_memmap(out / "d.npy", mode="w+", dtype=np.float16, shape=(total, max_t, 3, GRID_H, GRID_W))
    p_all[:n_b], c_all[:n_b], d_all[:n_b] = p_b, c_b, d_b
    for g, idxs in zip(gpus, idx_maps):
        if not idxs:
            continue
        pref = out / f"tmp_s9_g{g}"
        ps, cs, ds_ = np.load(f"{pref}_p.npy"), np.load(f"{pref}_cls.npy"), np.load(f"{pref}_d.npy")
        for loc, gi in enumerate(idxs):
            p_all[n_b + gi], c_all[n_b + gi], d_all[n_b + gi] = ps[loc], cs[loc], ds_[loc]
        for suf in ("_p.npy", "_cls.npy", "_d.npy"):
            Path(f"{pref}{suf}").unlink()
    p_all.flush(); c_all.flush(); d_all.flush()

    np.save(out / "pads.npy", np.concatenate([pads_b, np.stack(new_pads)], axis=0))
    np.save(out / "ep_lens.npy", np.concatenate([lens_b, np.array(new_lens, dtype=np.int64)]))
    np.save(out / "fam_ids.npy", np.concatenate([fams_b, np.array(new_fams, dtype=np.int64)]))
    # Keep validation strictly on the disjoint exploration families from base (zero sibling leakage!)
    np.save(out / "is_val.npy", np.concatenate([val_b, np.zeros(n_new, dtype=bool)]))
    torch.save(pca, out / "pca.pt")
    meta = dict(bmeta, sources=bmeta["sources"] + [str(f) for f in folders], episodes=total, families=next_fam, s9_appended=n_new)
    (out / "config.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Combined ds saved to {out}: {total} eps ({n_b} base + {n_new} s9 training-only, {int(val_b.sum())} disjoint val)", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    sc = sub.add_parser("collect")
    sc.add_argument("--game", default="sm64")
    sc.add_argument("--opener", type=Path, default=Path("runs/core/baselines/s8_access.pt"))
    sc.add_argument("--policy", type=Path)
    sc.add_argument("--out", type=Path, required=True)
    sc.add_argument("--episodes", type=int, default=96)
    sc.add_argument("--parallel", type=int, default=32)
    sc.add_argument("--steps", type=int, default=500)
    sc.add_argument("--budget", type=int, default=1400)
    sc.add_argument("--seed", type=int, required=True)
    sc.add_argument("--gpus", type=int, nargs="+", default=[0, 1])
    sc.add_argument("--device", default="cuda:0")

    se = sub.add_parser("encode")
    se.add_argument("--sources", nargs="+", required=True)
    se.add_argument("--out", type=Path, required=True)
    se.add_argument("--patch-dim", type=int, default=96)
    se.add_argument("--val-frac", type=float, default=0.125)
    se.add_argument("--flip", action="store_true")
    se.add_argument("--seed", type=int, default=101)
    se.add_argument("--gpus", type=int, nargs="+", default=[0, 1])

    st = sub.add_parser("train")
    st.add_argument("--dataset", type=Path, required=True)
    st.add_argument("--s9-root", type=Path, default=Path("runs/lab/S9-spatial/20261212"))
    st.add_argument("--out", type=Path, required=True)
    st.add_argument("--mode", choices=["gcbc", "gcbc_aux", "crl"], required=True)
    st.add_argument("--steps", type=int, default=5000)
    st.add_argument("--batch", type=int, default=128)
    st.add_argument("--seq-len", type=int, default=8)
    st.add_argument("--gamma", type=float, default=0.96)
    st.add_argument("--max-k", type=int, default=250)
    st.add_argument("--hidden", type=int, default=256)
    st.add_argument("--lr", type=float, default=3e-4)
    st.add_argument("--beta", type=float, default=0.5)
    st.add_argument("--q-alpha", type=float, default=0.35)
    st.add_argument("--cfg-w", type=float, default=0.75)
    st.add_argument("--stitch-weight", type=float, default=0.5)
    st.add_argument("--critic-warmup", type=int, default=800)
    st.add_argument("--eval-every", type=int, default=500)
    st.add_argument("--single-frame-goals", action="store_true")
    st.add_argument("--seed", type=int, default=7)
    st.add_argument("--device", default="cuda:0")

    sa = sub.add_parser("append-s9")
    sa.add_argument("--base", type=Path, required=True)
    sa.add_argument("--s9-root", type=Path, default=Path("runs/lab/S9-spatial/20261212"))
    sa.add_argument("--out", type=Path, required=True)
    sa.add_argument("--flip", action="store_true")
    sa.add_argument("--gpus", type=int, nargs="+", default=[0, 1])

    args = p.parse_args()
    if args.cmd == "collect":
        collect_round(args)
    elif args.cmd == "encode":
        encode_dataset(args)
    elif args.cmd == "append-s9":
        append_s9_training(args)
    elif args.cmd == "train":
        train_model(args)


if __name__ == "__main__":
    main()
