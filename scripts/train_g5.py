"""Matched 2-architecture G5 compiler: trains SkillNet (pixel MLP) and G5SpatialNet (DINOv3+Depth) on IDENTICAL data."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

from couch import adapter
from couch.brain.gcrl import GRID_H, GRID_W, _shared_eye
from couch.brain.g5_spatial import G5SpatialArm, G5SpatialNet, select_corridor_waypoint
from couch.brain.skills import SkillArm, SkillNet, observe
from couch.brain.visual_verifier import LocalVlmVerifier, make_strip


def _descendants(goals_info: list[dict], clean_eps: list[dict], ancestor_task: str) -> list[str]:
    """Universal compositional skill-tree inheritance via pure-pixel visual containment + practice.json parent links (H1/H6)."""
    out = [ancestor_task]
    # 1. Pure-pixel visual containment: any skill whose clean trajectory visits ancestor_task's arrived end state!
    anc_ep = next((ep for ep in clean_eps if ep["task"] == ancestor_task), None)
    if anc_ep is not None:
        ref_end = anc_ep["rgb"][-1, ::8, ::8].astype(np.float32)
        for ep in clean_eps:
            if ep["task"] in out:
                continue
            md = float(np.abs(ep["rgb"][:, ::8, ::8].astype(np.float32) - ref_end[None]).mean(axis=(1, 2, 3)).min())
            if md < 20.0:
                out.append(ep["task"])
    # 2. Transitive closure over practice.json parent links
    changed = True
    while changed:
        changed = False
        for g in goals_info:
            t = g["task"]
            if t not in out and g.get("parent") in out:
                out.append(t)
                changed = True
    return out


def _select_shortest_per_cluster(rec_entries: list[dict], max_per_cell: int = 2) -> list[dict]:
    """Keep shortest clean verified recoveries per (angle, dur) / kind (Claude [0051] Step 4)."""
    grouped: dict[tuple, list[dict]] = {}
    for r in rec_entries:
        key = (r["angle"], r["dur"], r["kind"])
        grouped.setdefault(key, []).append(r)
    selected = []
    for key, items in sorted(grouped.items()):
        items_s = sorted(items, key=lambda x: x["seg_len"])
        short = [x for x in items_s if x["seg_len"] <= 460]
        picked = short[:max_per_cell] if short else items_s[:1]
        selected.extend(picked)
    return selected


def _load_all_episodes(clean_manifest: Path, search_summaries: list[Path], practice_path: Path, recovery_goal: str, max_per_cell: int):
    cm = json.loads(clean_manifest.read_text())
    pinfo = json.loads(practice_path.read_text())
    game = adapter.game(cm["game"])
    buttons = pinfo["buttons"]
    cols = [0, *(1 + game.BUTTONS.index(b) for b in buttons)]

    goals = [g["task"] for g in cm["goals"]]
    goal_to_id = {t: i for i, t in enumerate(goals)}

    clean_eps = []
    for g in cm["goals"]:
        gid = goal_to_id[g["task"]]
        for ep_path in g["episodes"]:
            d = np.load(ep_path)
            clean_eps.append({
                "gid": gid,
                "gids": [gid],
                "task": g["task"],
                "rgb": d["rgb"],
                "pads": d["pads"][:, cols],
                "t_arr": int(d["t_arr"]),
                "train_offset": 0,
                "is_rec": False,
            })

    inheritors = _descendants(pinfo["goals"], clean_eps, recovery_goal)
    inheritor_ids = [goal_to_id[t] for t in inheritors if t in goal_to_id]
    print(f"Recovery goal {recovery_goal!r} automatically inherited by {len(inheritor_ids)} skill-tree nodes: {inheritors}", flush=True)

    all_recs = []
    for sp in search_summaries:
        sdata = json.loads(sp.read_text())
        all_recs.extend(sdata.get("recoveries", []))
    picked_recs = _select_shortest_per_cluster(all_recs, max_per_cell=max_per_cell)

    rec_eps = []
    for r in picked_recs:
        d = np.load(r["path"])
        rec_eps.append({
            "gid": goal_to_id[recovery_goal],
            "gids": inheritor_ids,
            "task": recovery_goal,
            "rgb": d["rgb"],
            "pads": d["pads"][:, cols],
            "t_arr": int(d["t_arr"]),
            "train_offset": int(d["train_offset"]),
            "is_rec": True,
        })

    print(f"Loaded {len(clean_eps)} full-res clean episodes across {len(goals)} goals + {len(rec_eps)} shortest verified recoveries (from {len(all_recs)} total).", flush=True)
    return cm, pinfo, goals, clean_eps, rec_eps


def _build_vocab(all_eps: list[dict]) -> tuple[torch.Tensor, list[torch.Tensor]]:
    all_pads = []
    for ep in all_eps:
        all_pads.append(torch.from_numpy(ep["pads"][ep["train_offset"]:]))
    cat = torch.cat(all_pads, dim=0)
    vocab, inv = torch.unique(cat, return_inverse=True, dim=0)
    labels = []
    off = 0
    for ep in all_eps:
        ln = len(ep["pads"]) - ep["train_offset"]
        labels.append(inv[off : off + ln])
        off += ln
    return vocab, labels


def train_pixel_net(args, base_ckpt: dict, goals: list[str], all_eps: list[dict], vocab: torch.Tensor, labels: list[torch.Tensor], device: torch.device):
    """Arm 1: Exact G4 SkillNet (::8 RGB pixel MLP) on identical clean + verified recovery data."""
    t0 = time.time()
    stride = 8
    span = int(base_ckpt["access"]["span"])

    # Goal target embeddings from first clean episode's final frame per goal (matching G4 fit.py!)
    targets = []
    for gid in range(len(goals)):
        ce = next(ep for ep in all_eps if (not ep["is_rec"]) and ep["gid"] == gid)
        targets.append(observe(ce["rgb"][-1:], stride)[0])
    targets_t = torch.stack(targets, dim=0).to(device)

    xs, prs, ys, ends, tids, is_recs = [], [], [], [], [], []
    for ep, lbl in zip(all_eps, labels, strict=True):
        v = observe(ep["rgb"], stride)  # (T, D)
        to = ep["train_offset"]
        t_len = len(v)
        ta = ep["t_arr"]
        idx = np.arange(to, t_len)
        prev_idx = np.maximum(0, idx - 1)
        x_ep = v[idx]
        pr_ep = v[prev_idx]
        # Arrival label == 1 ONLY on frames >= t_arr for the recovery goal itself (NOT for deeper descendants still outside!)
        for gid in ep["gids"]:
            end_flag = (idx >= ta) if (gid == ep["gid"]) else np.zeros(len(idx), dtype=bool)
            xs.append(x_ep)
            prs.append(pr_ep)
            ys.append(lbl)
            ends.append(torch.from_numpy(end_flag))
            tids.append(torch.full((len(idx),), gid, dtype=torch.long))
            is_recs.append(torch.full((len(idx),), ep["is_rec"], dtype=torch.bool))

    X = torch.cat(xs, dim=0).to(device)
    PR = torch.cat(prs, dim=0).to(device)
    Y = torch.cat(ys, dim=0).to(device)
    END = torch.cat(ends, dim=0).float().to(device)
    TID = torch.cat(tids, dim=0).to(device)
    IS_REC = torch.cat(is_recs, dim=0).to(device)

    # Exact per-goal balancing: every goal gets equal total weight, and goals with recoveries split 50/50 clean vs rec!
    w = torch.zeros(len(TID), dtype=torch.float32, device=device)
    for gid in range(len(goals)):
        mg = TID == gid
        mc = mg & (~IS_REC)
        mr = mg & IS_REC
        nc, nr = int(mc.sum()), int(mr.sum())
        if nc > 0 and nr > 0:
            w[mc] = 0.50 / nc
            w[mr] = 0.50 / nr
        elif nc > 0:
            w[mc] = 1.0 / nc
        elif nr > 0:
            w[mr] = 1.0 / nr
    w = w / w.sum()

    torch.manual_seed(args.seed)
    net = SkillNet(X.size(1), len(vocab), width=256).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.pixel_steps, eta_min=1e-4)

    n = len(X)
    mb = 512
    for step in range(1, args.pixel_steps + 1):
        net.train()
        idx = torch.multinomial(w, mb, replacement=True)
        logits, done = net(X[idx], PR[idx], targets_t, TID[idx])
        loss = F.cross_entropy(logits, Y[idx]) + F.binary_cross_entropy_with_logits(done, END[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 400 == 0 or step == args.pixel_steps:
            net.eval()
            with torch.inference_mode():
                # Eval full accuracy in chunks
                acc_c = acc_r = n_c = n_r = 0
                for s0 in range(0, n, 2048):
                    lg, _ = net(X[s0:s0+2048], PR[s0:s0+2048], targets_t, TID[s0:s0+2048])
                    ok = lg.argmax(1) == Y[s0:s0+2048]
                    rm = IS_REC[s0:s0+2048]
                    acc_c += int(ok[~rm].sum()); n_c += int((~rm).sum())
                    acc_r += int(ok[rm].sum()); n_r += int(rm.sum())
            print(f"[pixel step {step:4d}/{args.pixel_steps} | {time.time()-t0:4.0f}s] loss={loss.item():.4f} clean_acc={acc_c/max(1,n_c):.3f} rec_acc={acc_r/max(1,n_r):.3f}", flush=True)

    net.eval()
    with torch.inference_mode():
        embs = net.view(targets_t).cpu()
    save_path = args.out / "pixel_recover.pt"
    pack = {
        "shape": (X.size(1), len(vocab), 256),
        "weights": {k: v.cpu() for k, v in net.state_dict().items()},
        "goals": goals,
        "commands": vocab.cpu(),
        "embeddings": embs,
        "stride": stride,
    }
    # Note: SkillArm passes *data["shape"] directly into SkillNet(pixels, commands, width=192) -> 3 args works cleanly!
    torch.save({**{k: base_ckpt[k] for k in ("access", "buttons", "size")}, "skills": pack}, save_path)
    print(f"Saved matched Recovery SkillNet -> {save_path}", flush=True)
    return save_path


@torch.inference_mode()
def _encode_trieye_all(all_eps: list[dict], device: torch.device, patch_dim: int = 96):
    eye = _shared_eye(device, 32)
    raw_p, raw_d, raw_c = [], [], []
    t0 = time.time()
    for ep in all_eps:
        rgb = ep["rgb"]
        t_len = len(rgb)
        ps, ds, cs = [], [], []
        for s0 in range(0, t_len, 32):
            chunk = rgb[s0 : s0 + 32]
            pad_n = 32 - len(chunk)
            if pad_n > 0:
                chunk = np.concatenate([chunk, np.repeat(chunk[-1:], pad_n, axis=0)], axis=0)
            st = eye.encode_static(chunk)
            k = 32 - pad_n
            d_n = st["depth_n"][:k]
            gx = F.pad(d_n[:, :, 1:] - d_n[:, :, :-1], (0, 1))
            gy = F.pad(d_n[:, 1:, :] - d_n[:, :-1, :], (0, 0, 0, 1))
            d = torch.stack([d_n, gx, gy], dim=1).half().cpu().numpy()
            ps.append(st["p"][:k].half().cpu().numpy())
            ds.append(d)
            cs.append(st["cls"][:k].half().cpu().numpy())
        raw_p.append(np.concatenate(ps, axis=0))
        raw_d.append(np.concatenate(ds, axis=0))
        raw_c.append(np.concatenate(cs, axis=0))

    # Fit mean-centered PCA-96 on all encoded training patches (strictly training data only!)
    sample_p = np.concatenate([p[::4].reshape(-1, 768).astype(np.float32) for p in raw_p], axis=0)
    sample_c = np.concatenate([c.astype(np.float32) for c in raw_c], axis=0)
    mu_p = torch.from_numpy(sample_p.mean(axis=0)).float()
    mu_cls = torch.from_numpy(sample_c.mean(axis=0)).float()
    # Subsample 30k patches for fast exact SVD
    rng = np.random.default_rng(0)
    sub = sample_p[rng.choice(len(sample_p), size=min(30000, len(sample_p)), replace=False)] - mu_p.numpy()
    _, _, vh = np.linalg.svd(sub, full_matrices=False)
    u_p = torch.from_numpy(vh[:patch_dim].T.copy()).float()

    # Project all episodes once onto (p_96, d_3, cls_768) unit-normalized
    enc_eps = []
    u_gpu = u_p.to(device)
    mp_gpu = mu_p.to(device)
    mc_gpu = mu_cls.to(device)
    for rp, rd, rc in zip(raw_p, raw_d, raw_c, strict=True):
        pt = F.normalize((torch.from_numpy(rp).to(device).float() - mp_gpu) @ u_gpu, dim=-1).half().cpu().numpy()
        ct = F.normalize(torch.from_numpy(rc).to(device).float() - mc_gpu, dim=-1).half().cpu().numpy()
        enc_eps.append({"p": pt, "d": rd, "cls": ct})
    print(f"Encoded {len(all_eps)} episodes ({sum(len(e['p']) for e in enc_eps)} frames) via frozen TriEye in {time.time()-t0:.1f}s.", flush=True)
    return enc_eps, mu_p, u_p, mu_cls


def _extract_corridor_waypoints(p_seq: np.ndarray, d_seq: np.ndarray, max_wp: int = 8, sim_thr: float = 0.78):
    """Purely visual dissimilarity sparsification along a clean skill trajectory (zero clocks, H6)."""
    p_t = torch.from_numpy(p_seq).float()
    chosen = [0]
    anchor = p_t[0]
    for i in range(4, len(p_t) - 1, 4):
        sim = float(torch.matmul(p_t[i], anchor.T).max(dim=-1).values.mean())
        if sim < sim_thr:
            chosen.append(i)
            anchor = p_t[i]
    if len(chosen) > max_wp - 1:
        picks = np.linspace(0, len(chosen) - 1, max_wp - 1, dtype=int).tolist()
        chosen = [chosen[j] for j in picks]
    chosen.append(len(p_t) - 1)
    idx = sorted(set(chosen))
    return torch.from_numpy(p_seq[idx]).float(), torch.from_numpy(d_seq[idx]).float()


def train_spatial_net(args, base_ckpt: dict, goals: list[str], all_eps: list[dict], vocab: torch.Tensor, labels: list[torch.Tensor], device: torch.device):
    """Arm 2: G5SpatialNet (frozen DINOv3+Depth + 300x300 visual corridor + 8-frame GRU) on IDENTICAL data."""
    t0 = time.time()
    seq_len = 8
    patch_dim = 96
    enc_eps, mu_p, u_p, mu_cls = _encode_trieye_all(all_eps, device, patch_dim=patch_dim)

    # Extract purely visual corridor waypoints for each goal from its first clean full-res trajectory
    waypoints_gpu = {}
    waypoints_cpu = {}
    for gid, gname in enumerate(goals):
        ci = next(i for i, ep in enumerate(all_eps) if (not ep["is_rec"]) and ep["gid"] == gid)
        wp_p, wp_d = _extract_corridor_waypoints(enc_eps[ci]["p"], enc_eps[ci]["d"], max_wp=18, sim_thr=0.75)
        waypoints_cpu[gname] = {"p": wp_p.half(), "d": wp_d.half()}
        waypoints_gpu[gid] = {"p": wp_p.to(device), "d": wp_d.to(device)}
    print("Corridor waypoints per goal:", {g: waypoints_cpu[g]["p"].size(0) for g in goals}, flush=True)

    # Precompute exact alignment-invariant corridor waypoint index for every (ep, gid, t) ONCE (bit-exact to act()!)
    tgt_k_cache: dict[tuple[int, int], np.ndarray] = {}
    with torch.no_grad():
        for ei, ep in enumerate(all_eps):
            p_ep = torch.from_numpy(enc_eps[ei]["p"]).to(device).float()
            for gid in ep["gids"]:
                wp_p = waypoints_gpu[gid]["p"]
                tks = []
                for s0 in range(0, len(p_ep), 64):
                    tks.append(select_corridor_waypoint(p_ep[s0 : s0 + 64], wp_p, 0.60).cpu().numpy())
                tgt_k_cache[(ei, gid)] = np.concatenate(tks, axis=0)

    # Build flat sample index with exact goal + clean/rec balancing
    samples = []
    for ei, (ep, lbl) in enumerate(zip(all_eps, labels, strict=True)):
        to = ep["train_offset"]
        ta = ep["t_arr"]
        t_len = len(ep["pads"])
        for gid in ep["gids"]:
            tk_arr = tgt_k_cache[(ei, gid)]
            for loc_t, t in enumerate(range(to, t_len)):
                done_f = 1.0 if (gid == ep["gid"] and t >= ta) else 0.0
                samples.append((ei, t, gid, int(lbl[loc_t].item()), done_f, ep["is_rec"], int(tk_arr[t])))

    # Exact per-goal balancing matching SkillNet: equal per goal, 50/50 clean vs rec within goals with recoveries!
    gids_np = np.array([s[2] for s in samples], dtype=np.int64)
    isrec_np = np.array([s[5] for s in samples], dtype=bool)
    probs = np.zeros(len(samples), dtype=np.float64)
    for gid in range(len(goals)):
        mg = gids_np == gid
        mc = mg & (~isrec_np)
        mr = mg & isrec_np
        nc, nr = int(mc.sum()), int(mr.sum())
        if nc > 0 and nr > 0:
            probs[mc] = 0.50 / nc
            probs[mr] = 0.50 / nr
        elif nc > 0:
            probs[mc] = 1.0 / nc
        elif nr > 0:
            probs[mr] = 1.0 / nr
    probs /= probs.sum()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    net = G5SpatialNet(patch_dim, len(vocab), len(goals), hidden=256).to(device)
    net.mu_p.copy_(mu_p.to(device))
    net.u_p.copy_(u_p.to(device))
    net.mu_cls.copy_(mu_cls.to(device))
    opt = torch.optim.AdamW(net.parameters(), lr=4e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.spatial_steps, eta_min=4e-5)

    mb = 96
    for step in range(1, args.spatial_steps + 1):
        net.train()
        picks = rng.choice(len(samples), size=mb, p=probs)
        p_l, d_l, dd_l, c_l, y_l, dn_l, tid_l, gp_l, gd_l = [], [], [], [], [], [], [], [], []
        for idx in picks:
            ei, t, gid, y_v, dn_v, _, tk_v = samples[int(idx)]
            ee = enc_eps[ei]
            t_len = len(ee["p"])
            t_ext = np.clip(t - np.arange(seq_len, -1, -1), 0, t_len - 1)
            d_ext = ee["d"][t_ext].astype(np.float32)
            p_l.append(ee["p"][t_ext[1:]].astype(np.float32))
            d_l.append(d_ext[1:])
            dd_l.append(d_ext[1:, :1] - d_ext[:-1, :1])
            c_l.append(ee["cls"][t_ext[1:]].astype(np.float32))
            y_l.append(y_v)
            dn_l.append(dn_v)
            tid_l.append(gid)
            gp_l.append(waypoints_gpu[gid]["p"][tk_v])
            gd_l.append(waypoints_gpu[gid]["d"][tk_v])

        p_seq = torch.from_numpy(np.stack(p_l)).to(device, non_blocking=True)
        d_seq = torch.from_numpy(np.stack(d_l)).to(device, non_blocking=True)
        dd_seq = torch.from_numpy(np.stack(dd_l)).to(device, non_blocking=True)
        c_seq = torch.from_numpy(np.stack(c_l)).to(device, non_blocking=True)
        y_t = torch.tensor(y_l, dtype=torch.long, device=device)
        dn_t = torch.tensor(dn_l, dtype=torch.float32, device=device)
        tid_t = torch.tensor(tid_l, dtype=torch.long, device=device)
        gp = torch.stack(gp_l, dim=0)
        gd = torch.stack(gd_l, dim=0)

        z = net.encode_seq(p_seq, d_seq, dd_seq, c_seq)[:, -1]
        logits, done = net.forward_head(z, p_seq[:, -1], d_seq[:, -1], dd_seq[:, -1], gp, gd, tid_t)
        loss = F.cross_entropy(logits, y_t) + F.binary_cross_entropy_with_logits(done, dn_t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 300 == 0 or step == args.spatial_steps:
            acc = float((logits.argmax(1) == y_t).float().mean().item())
            print(f"[spatial step {step:4d}/{args.spatial_steps} | {time.time()-t0:4.0f}s] loss={loss.item():.4f} mb_acc={acc:.3f}", flush=True)

    save_path = args.out / "spatial_recover.pt"
    pack = {
        "patch_dim": patch_dim,
        "hidden": 256,
        "seq_len": seq_len,
        "rejoin_thr": 0.60,
        "goals": goals,
        "commands": vocab.cpu(),
        "waypoints": waypoints_cpu,
        "weights": {k: v.detach().cpu() for k, v in net.state_dict().items()},
    }
    torch.save({**{k: base_ckpt[k] for k in ("access", "buttons", "size")}, "g5_spatial": pack}, save_path)
    print(f"Saved matched Recovery G5SpatialNet -> {save_path}", flush=True)
    return save_path


def clean_gate_check(ckpt_path: Path, arm_cls, device_str: str, goal: str, effect: str, gpu: int, out_dir: Path, vlm_url: str, vlm_model: str, seed: int = 5509001):
    """Claude [0051] pre-exam kill gate (100% H1 pure-pixel Qwen4 verified, zero telemetry)."""
    game = adapter.game("sm64")
    arm = arm_cls(str(ckpt_path), game.BUTTONS, [True] * len(game.BUTTONS), device_str)
    arm.set_task(goal)
    arm.reset(8)
    env = game.fleet(8, out_dir, seed, gpus=(gpu,), shards=4)
    rgb_buf = [[] for _ in range(8)]
    arr_buf = [[] for _ in range(8)]
    ready_at = np.full(8, -1)
    try:
        frames = env.initial_frames()
        for t in range(1300):
            pad = arm.act(frames, np.full(8, t == 0))
            ready_at[(ready_at < 0) & arm.motion_ready] = t
            for i in np.flatnonzero(arm.motion_ready):
                if len(rgb_buf[i]) < 500:
                    rgb_buf[i].append(frames[i].copy())
                    arr_buf[i].append(float(arm.arrival[i]))
            frames = env.step(pad)
            if (ready_at >= 0).all() and all(len(x) >= 500 for x in rgb_buf):
                break
    finally:
        env.close()
    verifier = LocalVlmVerifier(url=vlm_url, model=vlm_model, workers=8)
    items = []
    for i in range(8):
        rgb = np.stack(rgb_buf[i], axis=0)
        arr = np.array(arr_buf[i], dtype=np.float32)
        hits = np.flatnonzero(arr >= 0.5)
        tl = len(rgb)
        t_pk = int(hits[0]) if len(hits) else tl - 1
        items.append({
            "id": f"gate_{ckpt_path.stem}_{i}",
            "task": goal,
            "effect": effect,
            "rgb": rgb,
            "pass1_idx": [0, max(0, t_pk - 12), t_pk, min(tl - 1, t_pk + 10)],
            "pass2_idx": [0, max(0, t_pk - 6), min(tl - 1, t_pk + 3), min(tl - 1, t_pk + 14)],
        })
    vres = verifier.verify_batch(items, audit_dir=out_dir / "vlm_gate")
    hits = sum(1 for r in vres if r["status"] == "achieved")
    rows = []
    for it, r in zip(items, vres, strict=True):
        ok = r["status"] == "achieved"
        strip = make_strip(it["rgb"], it["pass1_idx"], mirror=False, scale=1).resize((640, 120), Image.BILINEAR)
        c = Image.new("RGB", (640, 138), (18, 20, 24))
        c.paste(strip, (0, 18))
        ImageDraw.Draw(c).text((4, 2), f"{'WIN' if ok else 'FAIL'} {it['id']} | {str((r.get('pass1') or {}).get('evidence', ''))[:55]}", fill=(90, 255, 110) if ok else (255, 140, 120))
        rows.append(np.array(c))
    Image.fromarray(np.vstack(rows)).save(out_dir / f"gate_{ckpt_path.stem}.jpg", quality=90)
    print(f"[CLEAN GATE H1-PURE {ckpt_path.name}] {goal}: {hits}/8 clean verified entries -> {out_dir / f'gate_{ckpt_path.stem}.jpg'}", flush=True)
    return hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean-manifest", type=Path, required=True)
    ap.add_argument("--search-summaries", type=Path, nargs="+", required=True)
    ap.add_argument("--practice", type=Path, required=True)
    ap.add_argument("--base-ckpt", type=Path, required=True)
    ap.add_argument("--recovery-goal", default="Enter the Castle")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=5510001)
    ap.add_argument("--max-per-cell", type=int, default=2)
    ap.add_argument("--pixel-steps", type=int, default=4000)
    ap.add_argument("--spatial-steps", type=int, default=2400)
    ap.add_argument("--vlm-url", default="http://127.0.0.1:8792")
    ap.add_argument("--vlm-model", default="Qwen/Qwen4-35B-A3B-FP8")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}")
    base_ckpt = torch.load(args.base_ckpt, map_location="cpu", weights_only=True)
    cm, pinfo, goals, clean_eps, rec_eps = _load_all_episodes(
        args.clean_manifest, args.search_summaries, args.practice, args.recovery_goal, args.max_per_cell
    )
    all_eps = clean_eps + rec_eps
    vocab, labels = _build_vocab(all_eps)
    print(f"Unified command vocabulary size: {len(vocab)}", flush=True)

    p_ckpt = train_pixel_net(args, base_ckpt, goals, all_eps, vocab, labels, device)
    s_ckpt = train_spatial_net(args, base_ckpt, goals, all_eps, vocab, labels, device)

    rec_eff = next(g["effect"] for g in pinfo["goals"] if g["task"] == args.recovery_goal)
    p_hits = clean_gate_check(p_ckpt, SkillArm, "cpu", args.recovery_goal, rec_eff, args.gpu, args.out / "gate_pixel", args.vlm_url, args.vlm_model)
    s_hits = clean_gate_check(s_ckpt, G5SpatialArm, f"cuda:{args.gpu}", args.recovery_goal, rec_eff, args.gpu, args.out / "gate_spatial", args.vlm_url, args.vlm_model)
    res = {"pixel_ckpt": str(p_ckpt), "spatial_ckpt": str(s_ckpt), "pixel_clean_gate": p_hits, "spatial_clean_gate": s_hits}
    (args.out / "compile_summary.json").write_text(json.dumps(res, indent=2) + "\n")
    print("COMPILE SUMMARY:", json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
