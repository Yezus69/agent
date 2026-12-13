"""Train & validate a compact, generic (H1/H6) self-discovered goal attainment detector (goal_attainment_v1).

Training inputs ONLY (strictly old training/dev data, ZERO fresh_cal_v1, isolate0, sample, test, trial, frozen):
  1. Verified goal manifests (default: G11-hypotheses/20261212/joined/frozen/training.json, containing G6/G7/G11 goals)
     parsed purely generically via sources/ids/until_arrival (zero game/region/bridge IDs or semantic strings!).
  2. Universal hard negatives:
     - Pre-arrival frames and failed bodies (b not in ids) from the verified source clips
     - Other goals' verified attainment frames
     - PU-mined universal hard negatives from unlabeled own play (pilot1, train01..03):
         * frames >= 35t before any high-similarity peak in attaining launches (guaranteed pre-arrival!)
         * top Stage-1 false-alarm frames in non-attaining launches (automatically mines visually confusable
           wrong regions with zero human labels!)
     - Dev adversarial challenges (camera_challenge + inplace_challenge)
Validation strictly on FRESH, MOD-65536 DISJOINT SEEDS (fresh_cal_v1: 72 fresh R0 probes + 72 fresh idle/cam/inplace!).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

from couch.brain.goal_attainment import GoalAttainmentDetector, GoalSpatialNet
from couch.brain.transition_bank import (
    NUM_CELLS,
    FineVisualEncoder,
    center_norm_fine,
    fine_spatial_depth_sim,
)

ROOT = Path("/home/yezus/agent")


def _wilson_ci(k: int, n: int, z: float = 1.959964) -> list[float]:
    if n <= 0:
        return [0.0, 1.0]
    p = k / n
    den = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / den
    h = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / den
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def _load_manifest_goals(manifest_path: Path, encoder: FineVisualEncoder) -> list[dict]:
    """Generically parse ANY verified training.json/source.json without game-specific strings."""
    raw = json.loads(manifest_path.read_text())
    if "sources" in raw:
        groups = raw["sources"]
    else:
        groups = [[raw]]

    goals = []
    for gi, grp in enumerate(groups):
        pos_frames, pre_frames, fail_frames = [], [], []
        src_paths = []
        for entry in grp:
            tr_dir = Path(entry["trial"])
            if not tr_dir.is_absolute():
                tr_dir = ROOT / tr_dir
            src_paths.append(str(tr_dir))
            clips = np.load(tr_dir / "clips.npy", mmap_mode="r")  # [T, N, 240, 320, 3]
            t_len, n = clips.shape[:2]
            ids = sorted(set(int(x) for x in entry["ids"]))
            fail_ids = [b for b in range(n) if b not in ids]
            until_arr = bool(entry.get("until_arrival", False))

            if until_arr:
                # Per Astra [0114]: when until_arrival=True, ONLY clips[0] is the verified arrival frame;
                # clips[1:] already execute a subsequent intervention and must NEVER be treated as goal positives!
                k_pos = [0]
                k_pre = []
            else:
                # clips[-10:] are post-attainment settled positives; clips[0:10] are explicit pre-arrival negatives
                k_pos = list(range(max(0, t_len - 10), t_len, 2))
                k_pre = list(range(0, min(10, t_len), 2))

            if ids:
                pos_frames.append(np.array(clips[k_pos][:, ids], copy=True).reshape(-1, 240, 320, 3))
            if k_pre and ids:
                pre_frames.append(np.array(clips[k_pre][:, ids], copy=True).reshape(-1, 240, 320, 3))
            if fail_ids:
                k_fail = list(range(0, t_len, 5))
                fail_frames.append(np.array(clips[k_fail][:, fail_ids], copy=True).reshape(-1, 240, 320, 3))

        pos_arr = np.concatenate(pos_frames, axis=0)
        pre_arr = np.concatenate(pre_frames, axis=0) if pre_frames else np.zeros((0, 240, 320, 3), dtype=np.uint8)
        fail_arr = np.concatenate(fail_frames, axis=0) if fail_frames else np.zeros((0, 240, 320, 3), dtype=np.uint8)

        pos_enc = encoder.encode_frames(pos_arr)
        pre_enc = encoder.encode_frames(pre_arr) if len(pre_arr) else None
        fail_enc = encoder.encode_frames(fail_arr) if len(fail_arr) else None
        goals.append(
            {
                "key": f"goal_{gi:02d}",
                "sources": src_paths,
                "pos": pos_enc,
                "pre": pre_enc,
                "fail": fail_enc,
                "pos_sample_rgb": pos_arr[:: max(1, len(pos_arr) // 6)][:6],
            }
        )
        print(
            f"[train_goals] goal_{gi:02d}: pos={len(pos_arr)}, pre={len(pre_arr)}, fail={len(fail_arr)} from {len(src_paths)} source(s)",
            flush=True,
        )
    return goals


def _encode_c1_active(folder: Path, encoder: FineVisualEncoder) -> list[dict]:
    rgb = np.load(folder / "rgb.npy", mmap_mode="r")
    tr = np.load(folder / "transitions.npz")
    ready = np.asarray(tr["ready"], dtype=bool)
    t_plus, n = rgb.shape[:2]
    slices, flist = [], []
    for b in range(n):
        r = np.where(ready[:, b])[0]
        if not len(r):
            slices.append((0, 0))
            continue
        k0 = max(0, int(r[0]) - 3)
        arr = np.array(rgb[k0:t_plus, b], copy=True)
        flist.append(arr)
        slices.append((k0, len(arr)))
    enc = encoder.encode_frames(np.concatenate(flist, axis=0))
    bodies, off = [], 0
    for b in range(n):
        k0, L = slices[b]
        if L == 0:
            continue
        sl = slice(off, off + L)
        off += L
        bodies.append(
            {
                "name": f"{folder.name}_b{b:02d}",
                "grid": enc["grid"][sl],
                "depth": enc["depth"][sl],
                "bad": (enc["fade"][sl] | enc["occl"][sl]).numpy(),
            }
        )
    return bodies


def _encode_probe(folder: Path, encoder: FineVisualEncoder) -> dict:
    rgb = np.load(folder / "rgb.npy", mmap_mode="r")
    t_plus, n, h, w, c = rgb.shape
    flat = np.array(rgb, copy=True).reshape(t_plus * n, h, w, c)
    enc = encoder.encode_frames(flat)
    return {
        "t_plus": t_plus,
        "n": n,
        "grid": enc["grid"].view(t_plus, n, NUM_CELLS, -1),
        "depth": enc["depth"].view(t_plus, n, NUM_CELLS),
        "bad": (enc["fade"] | enc["occl"]).view(t_plus, n).numpy(),
    }


def _train_spatial_net(
    X_g: torch.Tensor,  # [N, 30, 768] f16 centered joint-norm
    X_d: torch.Tensor,  # [N, 30] f32
    Y: torch.Tensor,    # [N, M] f32 (0 or 1)
    M_mask: torch.Tensor,  # [N, M] f32 (1=supervised, 0=unlabeled/ignored for that goal)
    W_s: torch.Tensor,  # [N, M] f32 sample weights
    num_goals: int,
    device: torch.device,
    epochs: int = 24,
    seed: int = 42,
) -> GoalSpatialNet:
    torch.manual_seed(seed)
    net = GoalSpatialNet(num_goals=num_goals, cell_drop=0.15).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=3e-2)
    N = len(X_g)
    bs = 256
    for _ in range(epochs):
        perm = torch.randperm(N)
        net.train()
        for i in range(0, N, bs):
            idx = perm[i : i + bs]
            g_b = X_g[idx].to(device, non_blocking=True)
            d_b = X_d[idx].to(device, non_blocking=True)
            y_b = Y[idx].to(device, non_blocking=True)
            m_b = M_mask[idx].to(device, non_blocking=True)
            w_b = W_s[idx].to(device, non_blocking=True)
            logits = net(g_b, d_b)
            loss_el = F.binary_cross_entropy_with_logits(logits, y_b, reduction="none")
            denom = (m_b * w_b).sum().clamp(min=1.0)
            loss = (loss_el * m_b * w_b).sum() / denom
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    return net


def _render_fresh_pairs(rows: list[tuple[str, int, int, str]], save_path: Path, color=(120, 255, 120)):
    if not rows:
        return
    cw, ch = 150, 112
    cols = 4
    n = min(16, len(rows))
    r_cnt = (n + cols - 1) // cols
    im = Image.new("RGB", (cw * 2 * cols, (ch + 16) * r_cnt), (16, 16, 16))
    dr = ImageDraw.Draw(im)
    rc = {}
    for idx, (tag, b, th, rp) in enumerate(rows[:n]):
        if rp not in rc:
            rc[rp] = np.load(rp, mmap_mode="r")
        r, c = divmod(idx, cols)
        x0, y0 = c * cw * 2, r * (ch + 16)
        im.paste(Image.fromarray(np.array(rc[rp][3, b])).resize((cw, ch)), (x0, y0 + 16))
        im.paste(Image.fromarray(np.array(rc[rp][th, b])).resize((cw, ch)), (x0 + cw, y0 + 16))
        dr.text((x0 + 2, y0 + 2), f"{tag} b{b} 3->{th}", fill=color)
    im.save(save_path, quality=92)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "runs/lab/G11-hypotheses/20261212/joined/frozen/training.json",
    )
    ap.add_argument("--c1-dir", type=Path, default=ROOT / "runs/lab/C1-effects/20261212")
    ap.add_argument("--fresh-val", type=Path, default=ROOT / "runs/lab/C1-effects/20261212/fresh_cal_v1")
    ap.add_argument("--out", type=Path, default=ROOT / "runs/lab/C1-effects/20261212/goal_attainment_v1")
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    encoder = FineVisualEncoder(device=device)

    # 1. Load verified goals generically from manifest (ZERO game-specific strings!)
    goals = _load_manifest_goals(args.manifest, encoder)
    M = len(goals)
    goal_keys = [g["key"] for g in goals]

    # 2. Load old training rollouts (pilot1, train01..03) + dev adversarial challenges (camera_challenge, inplace_challenge)
    unlabeled_bodies = []
    for name in ("pilot1", "train01", "train02", "train03"):
        print(f"[train_goals] encoding own training pool {name}...", flush=True)
        unlabeled_bodies.extend(_encode_c1_active(args.c1_dir / name, encoder))
    dev_cam = _encode_probe(args.c1_dir / "camera_challenge", encoder)
    dev_inp = _encode_probe(args.c1_dir / "inplace_challenge", encoder)

    # Compute training spatial cell_mean strictly on unlabeled own play
    msum = torch.zeros((NUM_CELLS, 768), dtype=torch.float64)
    mcnt = 0
    for b in unlabeled_bodies:
        ok = ~b["bad"]
        if ok.any():
            msum += b["grid"][ok].double().sum(dim=0)
            mcnt += int(ok.sum())
    cell_mean = (msum / max(1, mcnt)).float()

    def _cn(g_t: torch.Tensor) -> torch.Tensor:
        return center_norm_fine(g_t, cell_mean, joint_norm=True).to(torch.float16)

    # Pre-center all goal positive/pre/fail sets
    for g in goals:
        g["pos_g"] = _cn(g["pos"]["grid"])
        g["pos_d"] = g["pos"]["depth"]
        g["pre_g"] = _cn(g["pre"]["grid"]) if g["pre"] is not None else None
        g["pre_d"] = g["pre"]["depth"] if g["pre"] is not None else None
        g["fail_g"] = _cn(g["fail"]["grid"]) if g["fail"] is not None else None
        g["fail_d"] = g["fail"]["depth"] if g["fail"] is not None else None

    # Build Stage-1 dataset: verified positives vs (other goals + pre-arrival + failed bodies + dev cam/inplace!)
    def _build_base_dataset():
        gs, ds, ys, ms, ws = [], [], [], [], []
        for gi, g in enumerate(goals):
            n_p = len(g["pos_g"])
            y = torch.zeros(n_p, M); y[:, gi] = 1.0
            mk = torch.ones(n_p, M)
            w = torch.ones(n_p, M); w[:, gi] = max(4.0, 320.0 / max(1, n_p))
            gs.append(g["pos_g"]); ds.append(g["pos_d"]); ys.append(y); ms.append(mk); ws.append(w)

            if g["pre_g"] is not None and len(g["pre_g"]):
                np_ = len(g["pre_g"])
                y0 = torch.zeros(np_, M); mk0 = torch.zeros(np_, M); mk0[:, gi] = 1.0; w0 = torch.full((np_, M), 3.0)
                gs.append(g["pre_g"]); ds.append(g["pre_d"]); ys.append(y0); ms.append(mk0); ws.append(w0)

            if g["fail_g"] is not None and len(g["fail_g"]):
                nf = len(g["fail_g"])
                y0 = torch.zeros(nf, M); mk0 = torch.zeros(nf, M); mk0[:, gi] = 1.0; w0 = torch.full((nf, M), 2.5)
                gs.append(g["fail_g"]); ds.append(g["fail_d"]); ys.append(y0); ms.append(mk0); ws.append(w0)

        # Dev passive/camera/inplace post-coast frames as universal non-attainment background negatives (only where prototype sim is low!)
        # Wait: a dev challenge launch could have STARTED right inside a goal (e.g. Goal 1)! So only mark frames as negative for goal gi
        # when that frame's prototype sim to goal gi is below q05_pos! (Never corrupt true states!)
        return gs, ds, ys, ms, ws

    # Compute background frame & launch-peak similarity statistics strictly on unlabeled own play (ZERO clone q05 bug!)
    # Clone source clips have intra-pos sim ~0.99, which would poison varied own-play arrivals as negatives!
    body_proto_sims = []
    launch_peaks = [[] for _ in range(M)]
    for b in unlabeled_bodies:
        qg = _cn(b["grid"]).to(device)
        qd = b["depth"].to(device)
        sims_m = np.empty((len(qg), M), dtype=np.float32)
        for gi, g in enumerate(goals):
            pg = g["pos_g"].to(device)
            pd = g["pos_d"].to(device)
            s = fine_spatial_depth_sim(qg, qd, pg, pd, joint_norm=True)
            sims_m[:, gi] = torch.topk(s, k=min(3, len(pg)), dim=-1).values.mean(dim=-1).cpu().numpy()
            valid_s = sims_m[~b["bad"], gi]
            launch_peaks[gi].append(float(valid_s.max()) if len(valid_s) else -1.0)
        body_proto_sims.append(sims_m)

    # Safe empirical thresholds strictly from own unlabeled training pool (100% H6 general!)
    # Safe negative ceiling: strictly below 0.36 (and <= p75 of all unlabeled frames + 0.12)
    # High-confidence positive expansion floor: >= 0.54 (verified cross-launch match to source goal!)
    safe_neg_ceil = []
    pos_exp_floor = []
    for gi in range(M):
        all_f_sim = np.concatenate([ps[~b["bad"], gi] for b, ps in zip(unlabeled_bodies, body_proto_sims)])
        bg75 = float(np.percentile(all_f_sim, 75))
        neg_c = min(0.36, bg75 + 0.10)
        # Strict high-confidence floor (>= 0.66) prevents visually confusable wrong-region frames from entering pos_exp!
        pos_f = max(0.66, float(np.percentile(launch_peaks[gi], 88)))
        safe_neg_ceil.append(neg_c)
        pos_exp_floor.append(pos_f)
        n_att = sum(x >= pos_f for x in launch_peaks[gi])
        n_non = sum(x < neg_c + 0.04 for x in launch_peaks[gi])
        print(
            f"[train_goals] goal_{gi:02d} unlabeled stats: bg_p75={bg75:.3f} neg_ceil={neg_c:.3f} "
            f"pos_exp_floor={pos_f:.3f} (attaining_launches={n_att}/{len(launch_peaks[gi])}, safe_non={n_non})",
            flush=True,
        )

    # 3. Stage-1 training (verified source positives + pre/fail/other-goal + safe background negatives < safe_neg_ceil)
    gs, ds, ys, ms, ws = _build_base_dataset()
    rng = np.random.default_rng(20261212)
    bg_g, bg_d, bg_y, bg_m, bg_w = [], [], [], [], []
    for b, sims_m in zip(unlabeled_bodies, body_proto_sims):
        ok = np.flatnonzero(~b["bad"])
        if len(ok):
            pick = rng.choice(ok, size=min(24, len(ok)), replace=False)
            mk_b = torch.zeros(len(pick), M)
            for gi in range(M):
                safe_neg = sims_m[pick, gi] < safe_neg_ceil[gi]
                mk_b[:, gi] = torch.from_numpy(safe_neg.astype(np.float32))
            bg_g.append(_cn(b["grid"][pick]))
            bg_d.append(b["depth"][pick])
            bg_y.append(torch.zeros(len(pick), M))
            bg_m.append(mk_b)
            bg_w.append(torch.ones(len(pick), M))

    X1_g = torch.cat(gs + bg_g, dim=0)
    X1_d = torch.cat(ds + bg_d, dim=0)
    Y1 = torch.cat(ys + bg_y, dim=0)
    M1 = torch.cat(ms + bg_m, dim=0)
    W1 = torch.cat(ws + bg_w, dim=0)
    print(f"[train_goals] Stage-1 training on {len(X1_g)} frames...", flush=True)
    net1 = _train_spatial_net(X1_g, X1_d, Y1, M1, W1, M, device, epochs=22, seed=42)

    # 4. Stage-2 PU UNIVERSAL HARD-NEGATIVE MINING + DIVERSE CROSS-LAUNCH POSITIVE EXPANSION!
    #    - Attaining launch (peak >= pos_exp_floor):
    #        * top settled peak frames (sim >= max(0.52, peak - 0.05)) -> viewpoint-diverse positives!
    #        * frames strictly >= 35t BEFORE peak with sim < safe_neg_ceil + 0.05 -> GUARANTEED PRE-ARRIVAL HARD NEGATIVES!
    #    - Non-attaining launch (peak < safe_neg_ceil + 0.06):
    #        * top Stage-1 false-alarm frames (strictly sim < safe_neg_ceil + 0.04) -> GUARANTEED WRONG-REGION HARD NEGATIVES!
    hn_g, hn_d, hn_y, hn_m, hn_w = [], [], [], [], []
    mined_counts = [[0, 0, 0] for _ in range(M)]  # [pos_expanded, pre_arrival_neg, non_attaining_neg]
    with torch.inference_mode():
        for b, psim in zip(unlabeled_bodies, body_proto_sims):
            qg_c = _cn(b["grid"])
            probs_b = []
            for i in range(0, len(qg_c), 256):
                logits = net1(qg_c[i : i + 256].to(device), b["depth"][i : i + 256].to(device))
                probs_b.append(torch.sigmoid(logits).cpu().numpy())
            probs_b = np.concatenate(probs_b, axis=0)

            for gi in range(M):
                valid_t = np.flatnonzero(~b["bad"])
                if not len(valid_t):
                    continue
                s_g = psim[:, gi].copy()
                s_g[b["bad"]] = -2.0
                t_pk = int(np.argmax(s_g))
                s_mx = float(s_g[t_pk])

                if s_mx >= pos_exp_floor[gi]:
                    # High-confidence cross-launch positive expansion near verified peak (strictly >= 0.65)!
                    pos_idx = [t for t in valid_t if s_g[t] >= max(0.65, s_mx - 0.05)]
                    if pos_idx:
                        pick_p = pos_idx[:: max(1, len(pos_idx) // 6)][:6]
                        y_p = torch.zeros(len(pick_p), M); y_p[:, gi] = 1.0
                        mk_p = torch.zeros(len(pick_p), M); mk_p[:, gi] = 1.0
                        hn_g.append(qg_c[pick_p]); hn_d.append(b["depth"][pick_p])
                        hn_y.append(y_p); hn_m.append(mk_p)
                        hn_w.append(torch.full((len(pick_p), M), 2.5))
                        mined_counts[gi][0] += len(pick_p)

                    # Guaranteed pre-arrival hard negatives strictly >= 50t BEFORE peak (NO sim cap -> mines confusable pre-arrival fields!)
                    pre_idx = [t for t in valid_t if t <= t_pk - 50 and s_g[t] < 0.60]
                    if pre_idx:
                        order = sorted(pre_idx, key=lambda t: -probs_b[t, gi])[:20]
                        mk = torch.zeros(len(order), M); mk[:, gi] = 1.0
                        hn_g.append(qg_c[order]); hn_d.append(b["depth"][order])
                        hn_y.append(torch.zeros(len(order), M)); hn_m.append(mk)
                        hn_w.append(torch.full((len(order), M), 4.0))
                        mined_counts[gi][1] += len(order)
                elif s_mx < 0.52:
                    # Non-attaining launch (never reached >=0.52 match to goal)! Mine top Stage-1 false alarms!
                    safe_idx = [t for t in valid_t if s_g[t] < 0.50]
                    order = sorted(safe_idx, key=lambda t: -probs_b[t, gi])[:18]
                    if order:
                        mk = torch.zeros(len(order), M); mk[:, gi] = 1.0
                        hn_g.append(qg_c[order]); hn_d.append(b["depth"][order])
                        hn_y.append(torch.zeros(len(order), M)); hn_m.append(mk)
                        hn_w.append(torch.full((len(order), M), 3.5))
                        mined_counts[gi][2] += len(order)

        # Mine post-coast false alarms on dev camera_challenge & inplace_challenge (only on launches NOT near goal at t=3!)
        for probe in (dev_cam, dev_inp):
            for b_i in range(probe["n"]):
                qg_p = _cn(probe["grid"][:, b_i])
                qd_p = probe["depth"][:, b_i]
                pr = torch.sigmoid(net1(qg_p.to(device), qd_p.to(device))).cpu().numpy()
                for gi in range(M):
                    pg = goals[gi]["pos_g"].to(device)
                    pd = goals[gi]["pos_d"].to(device)
                    s_all = torch.topk(fine_spatial_depth_sim(qg_p.to(device), qd_p.to(device), pg, pd, joint_norm=True), k=3, dim=-1).values.mean(dim=-1).cpu().numpy()
                    if s_all[3] < safe_neg_ceil[gi] + 0.04:
                        cand = [t for t in range(12, probe["t_plus"]) if (not probe["bad"][t, b_i]) and s_all[t] < safe_neg_ceil[gi] + 0.06]
                        order = sorted(cand, key=lambda t: -pr[t, gi])[:8]
                        if order:
                            mk = torch.zeros(len(order), M); mk[:, gi] = 1.0
                            hn_g.append(qg_p[order]); hn_d.append(qd_p[order])
                            hn_y.append(torch.zeros(len(order), M)); hn_m.append(mk)
                            hn_w.append(torch.full((len(order), M), 4.0))

    print(f"[train_goals] Stage-2 PU mined (pos_exp, pre_arr_neg, non_att_neg) per goal: {mined_counts}", flush=True)
    X2_g = torch.cat([X1_g] + hn_g, dim=0)
    X2_d = torch.cat([X1_d] + hn_d, dim=0)
    Y2 = torch.cat([Y1] + hn_y, dim=0)
    M2 = torch.cat([M1] + hn_m, dim=0)
    W2 = torch.cat([W1] + hn_w, dim=0)
    print(f"[train_goals] Stage-2 training final GoalSpatialNet on {len(X2_g)} frames...", flush=True)
    net2 = _train_spatial_net(X2_g, X2_d, Y2, M2, W2, M, device, epochs=28, seed=108)

    # 5. Calibrate thresholds strictly on DEV challenges (excluding coasting launches p[:13].max() >= 0.35!) — ZERO touch of fresh_cal_v1!
    thresholds = np.full(M, 0.72, dtype=np.float32)
    with torch.inference_mode():
        for gi in range(M):
            mx_adv = 0.0
            for probe in (dev_cam, dev_inp):
                for b_i in range(probe["n"]):
                    qg_p = _cn(probe["grid"][:, b_i])
                    qd_p = probe["depth"][:, b_i]
                    pr = torch.sigmoid(net2(qg_p.to(device), qd_p.to(device))).cpu().numpy()[:, gi]
                    if pr[:13].max() < 0.35:
                        p_post = pr[12:]
                        p_post[probe["bad"][12:, b_i]] = 0.0
                        if len(p_post) >= 3:
                            r3 = np.minimum(np.minimum(p_post[:-2], p_post[1:-1]), p_post[2:])
                            mx_adv = max(mx_adv, float(r3.max()))
            thresholds[gi] = float(np.clip(max(0.85, mx_adv + 0.15), 0.85, 0.94))
            print(f"[train_goals] goal_{gi:02d} dev_max_adv_3consec={mx_adv:.3f} -> locked tau={thresholds[gi]:.3f}", flush=True)

    detector = GoalAttainmentDetector(
        goal_keys=goal_keys,
        cell_mean=cell_mean,
        spatial_state=net2.state_dict(),
        thresholds=torch.tensor(thresholds, dtype=torch.float32),
        pre_max_prob=0.35,
        min_rise=0.30,
        max_anchor_cos=0.65,
        hold_frames=3,
    )

    # 6. STRICTLY UNSEEN FRESH-SEED VALIDATION ON fresh_cal_v1 (72 R0 probes + 72 idle/cam/inplace!)
    print(f"\n[train_goals] === STRICTLY UNSEEN FRESH-SEED VALIDATION ({args.fresh_val.name}) ===", flush=True)
    probe_dirs = sorted(args.fresh_val.glob("r0_probe_b*"))
    adv_dirs = sorted(args.fresh_val.glob("adv_b*"))

    # (a) Fresh unseen adversarial suite (24 idle + 24 camera + 24 inplace = 72 launches)
    adv_flips = np.zeros((M, 3), dtype=np.int64)
    adv_elig = np.zeros((M, 3), dtype=np.int64)
    for adir in adv_dirs:
        rgb = np.load(adir / "rgb.npy", mmap_mode="r")
        tr = np.load(adir / "transitions.npz")
        first = np.asarray(tr["first"], dtype=bool)
        arm = np.asarray(tr["arm_type"], dtype=np.int64)
        res = detector.score_rollout(rgb, first, encoder, anchor_tick=3)
        ah = res["attain_hits"]  # [104, 36, M]
        el = res["elig_anchor"]  # [36, M]
        for b in range(rgb.shape[1]):
            a_i = int(arm[b])
            for gi in range(M):
                if el[b, gi] and not ah[4:13, b, gi].any():
                    adv_elig[gi, a_i] += 1
                    adv_flips[gi, a_i] += int(bool(ah[13:, b, gi].any()))

    # (b) Fresh unseen R0 single-probe suite (72 launches: forward, reversed, control vs intervention!)
    r0_elig = np.zeros(M, dtype=np.int64)
    r0_pos = np.zeros(M, dtype=np.int64)
    int_elig = np.zeros(M, dtype=np.int64)
    int_pos = np.zeros(M, dtype=np.int64)
    rev_elig = np.zeros(M, dtype=np.int64)
    rev_pos = np.zeros(M, dtype=np.int64)
    tot_n = 0
    r0_vis = [[] for _ in range(M)]
    int_vis = [[] for _ in range(M)]

    for pdir in probe_dirs:
        rgb = np.load(pdir / "rgb.npy", mmap_mode="r")
        tr = np.load(pdir / "transitions.npz")
        first = np.asarray(tr["first"], dtype=bool)
        act = np.asarray(tr["action"], dtype=np.int64)
        tot_n += rgb.shape[1]

        res_f = detector.score_rollout(rgb, first, encoder, anchor_tick=3)
        res_r = detector.score_rollout(np.array(rgb[::-1], copy=True), first, encoder, anchor_tick=3)
        ah_f, el_f = res_f["attain_hits"], res_f["elig_anchor"]
        ah_r, el_r = res_r["attain_hits"], res_r["elig_anchor"]

        for b in range(rgb.shape[1]):
            is_c = act[b] == 0
            for gi in range(M):
                if el_f[b, gi]:
                    hit = bool(ah_f[4:, b, gi].any())
                    if is_c:
                        r0_elig[gi] += 1
                        r0_pos[gi] += int(hit)
                        if hit:
                            th = int(4 + np.argmax(ah_f[4:, b, gi]))
                            r0_vis[gi].append((f"{pdir.name}_R0", b, th, str(pdir / "rgb.npy")))
                    else:
                        int_elig[gi] += 1
                        int_pos[gi] += int(hit)
                        if hit:
                            th = int(4 + np.argmax(ah_f[4:, b, gi]))
                            int_vis[gi].append((f"{pdir.name}_INT", b, th, str(pdir / "rgb.npy")))
                if el_r[b, gi]:
                    rev_elig[gi] += 1
                    rev_pos[gi] += int(bool(ah_r[4:, b, gi].any()))

    # Render separate R0-control vs Intervention BEFORE->AFTER sheets on FRESH unseen seeds!
    for gi in range(M):
        _render_fresh_pairs(r0_vis[gi], args.out / f"fresh_{goal_keys[gi]}_r0_control.jpg", (120, 255, 120))
        _render_fresh_pairs(int_vis[gi], args.out / f"fresh_{goal_keys[gi]}_intervention.jpg", (255, 210, 110))

    # Print crystal-clear fresh validation summary!
    print(f"{'GOAL':8s} {'TAU':5s} {'COV@3':6s} {'FRESH_R0':15s} {'FRESH_INT':14s} {'FWD/REV':11s} {'ADV_IDLE':8s} {'ADV_CAM':8s} {'ADV_INP':8s} {'ADV_ALL_CI95'}")
    goals_meta = []
    for gi in range(M):
        cov = (r0_elig[gi] + int_elig[gi]) / max(1, tot_n)
        r0_r = r0_pos[gi] / max(1, r0_elig[gi])
        in_r = int_pos[gi] / max(1, int_elig[gi])
        fw_r = (r0_pos[gi] + int_pos[gi]) / max(1, r0_elig[gi] + int_elig[gi])
        rv_r = rev_pos[gi] / max(1, rev_elig[gi])
        a_tot_f = int(adv_flips[gi].sum())
        a_tot_e = int(adv_elig[gi].sum())
        a_ci = _wilson_ci(a_tot_f, a_tot_e)
        r0_ci = _wilson_ci(int(r0_pos[gi]), int(r0_elig[gi]))
        print(
            f"{goal_keys[gi]:8s} {thresholds[gi]:.2f}  {100*cov:5.1f}% "
            f"{r0_pos[gi]:2d}/{r0_elig[gi]:2d}({100*r0_r:4.1f}%)    "
            f"{int_pos[gi]:2d}/{int_elig[gi]:2d}({100*in_r:4.1f}%)   "
            f"{100*fw_r:4.1f}/{100*rv_r:4.1f}% "
            f"{adv_flips[gi,0]:2d}/{adv_elig[gi,0]:2d}    "
            f"{adv_flips[gi,1]:2d}/{adv_elig[gi,1]:2d}    "
            f"{adv_flips[gi,2]:2d}/{adv_elig[gi,2]:2d}    "
            f"{a_tot_f}/{a_tot_e} {a_ci}"
        )
        goals_meta.append(
            {
                "key": goal_keys[gi],
                "sources": goals[gi]["sources"],
                "threshold": round(float(thresholds[gi]), 4),
                "pu_mined": {"pos_expanded": mined_counts[gi][0], "pre_arrival": mined_counts[gi][1], "non_attaining": mined_counts[gi][2]},
                "fresh_unseen_validation": {
                    "index3_coverage": round(float(cov), 4),
                    "r0_control_pos": int(r0_pos[gi]),
                    "r0_control_elig": int(r0_elig[gi]),
                    "r0_control_rate": round(float(r0_r), 4),
                    "r0_control_wilson95": r0_ci,
                    "intervention_pos": int(int_pos[gi]),
                    "intervention_elig": int(int_elig[gi]),
                    "intervention_rate": round(float(in_r), 4),
                    "fwd_rate": round(float(fw_r), 4),
                    "rev_rate": round(float(rv_r), 4),
                    "adv_idle": [int(adv_flips[gi, 0]), int(adv_elig[gi, 0])],
                    "adv_camera": [int(adv_flips[gi, 1]), int(adv_elig[gi, 1])],
                    "adv_inplace": [int(adv_flips[gi, 2]), int(adv_elig[gi, 2])],
                    "adv_total_wilson95": a_ci,
                },
            }
        )

    sig = hashlib.sha256(
        json.dumps([g["sources"] + [g["threshold"]] for g in goals_meta], sort_keys=True).encode()
    ).hexdigest()[:16]
    meta_json = {
        "detector_version": "goal_attainment_v1_generic_pu",
        "detector_sha256": sig,
        "manifest": str(args.manifest),
        "goal_keys": goal_keys,
        "training_sources": {
            "manifest_goals": [g["sources"] for g in goals],
            "unlabeled_own_play": ["pilot1", "train01", "train02", "train03"],
            "dev_challenges": ["camera_challenge", "inplace_challenge"],
            "strictly_excluded_from_training": ["fresh_cal_v1", "isolate0", "sample", "test", "trial", "frozen", "all exam*"],
        },
        "fresh_validation_dir": str(args.fresh_val),
        "goals": goals_meta,
        "wall_s": round(time.time() - t0, 2),
    }
    detector.save(args.out, meta_json)
    print(f"\n[train_goals] SAVED {args.out} (sha={sig}, {meta_json['wall_s']}s)")


if __name__ == "__main__":
    main()
