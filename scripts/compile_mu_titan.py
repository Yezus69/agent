import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from couch import adapter
from couch.brain.cortex import CortexArm, STILL
from couch.brain.mu_titan import (
    ENC_H,
    ENC_W,
    MuTitanNet,
    N_POLICIES,
    sample_actions,
)
from scripts.gate import EVAL, allowed_buttons
from scripts.train_mu_titan import eval_frozen, make_fast_env


def main():
    p = argparse.ArgumentParser(description="Stage-1 Online DAgger Compiler: Compile slow H1-H7 perceptual arm into 2ms MuTitanNet")
    p.add_argument("--game", default="sm64", choices=("sm64", "doom"))
    p.add_argument("--teacher-ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--bodies", type=int, default=16)
    p.add_argument("--ticks", type=int, default=1800)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--chunk-len", type=int, default=64)
    p.add_argument("--grad-steps", type=int, default=220)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--seed", type=int, default=3001)
    a = p.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda:0")
    t_dev = torch.device("cuda:1" if torch.cuda.device_count() >= 2 else "cuda:0")

    buttons = tuple(adapter.game(a.game).BUTTONS)
    nb = len(buttons)
    keep = allowed_buttons(a.game, buttons, "yaml", [])
    allowed_t = torch.from_numpy(keep).to(dev)
    B = int(a.bodies)
    T_ep = int(a.ticks)
    C = int(a.chunk_len)

    # Load H1-H7 clean perceptual teacher (on GPU 1 if available to keep GPU 0 crisp!)
    teacher = CortexArm(
        ckpt=a.teacher_ckpt,
        buttons=buttons,
        allowed=keep,
        device=t_dev,
        seed=a.seed,
        deterministic=False,
    )
    teacher.reset(B)

    net = MuTitanNet(n_buttons=nb, n_policies=N_POLICIES).to(dev)
    if dev.type == "cuda":
        net.enc.trunk = torch.compile(net.enc.trunk)
    opt = torch.optim.AdamW(net.parameters(), lr=float(a.lr), eps=1e-5, weight_decay=1e-4)

    # Dataset of T=64 chunks + diverse causal 3-frame clips for Stage-2 Qwen4 archive warm-seeding
    chunks: list[dict] = []
    seed_clips: list[dict] = []
    rng = np.random.default_rng(int(a.seed))
    betas = [1.0, 0.45, 0.20]

    for r_i in range(int(a.rounds)):
        beta = betas[min(r_i, len(betas) - 1)]
        t0 = time.perf_counter()
        env = make_fast_env(a.game, B, out_dir / f"sims_r{r_i}", a.seed + r_i * 97, buttons, (1,), restart_every=0)
        try:
            frames = env.initial_frames().copy()
            still = np.zeros((B, 1 + nb), dtype=np.uint8)
            still[:, 0] = STILL
            for _ in range(EVAL[a.game]["warmup"]):
                frames = env.step(still).copy()

            teacher.reset(B)
            net.eval()
            h_stu = net.init_state(B, dev)
            pol0 = torch.zeros(B, device=dev, dtype=torch.long)
            prev_stick_np = np.full(B, STILL, dtype=np.uint8)
            prev_btns_np = np.zeros((B, nb), dtype=np.uint8)

            # Per-episode buffers for chunking
            ep_imgs_120 = np.empty((T_ep, B, ENC_H, ENC_W, 3), dtype=np.uint8)
            ep_t_stick = np.empty((T_ep, B), dtype=np.uint8)
            ep_t_sw = np.empty((T_ep, B), dtype=bool)
            ep_t_btns = np.empty((T_ep, B, nb), dtype=np.uint8)
            ep_p_stick = np.empty((T_ep, B), dtype=np.uint8)
            ep_p_btns = np.empty((T_ep, B, nb), dtype=np.uint8)
            ep_firsts = np.empty((T_ep, B), dtype=bool)
            ep_depth = np.empty((T_ep, B, 15, 20), dtype=np.float16)
            ep_phi = np.empty((T_ep, B), dtype=np.float32)
            ep_haz = np.empty((T_ep, B), dtype=np.float32)

            # Rolling 16-tick raw 240x320 ring for harvesting causal 3-frame clips
            raw_ring = np.zeros((16, B, 240, 320, 3), dtype=np.uint8)
            l6_b = np.zeros(B, dtype=bool)
            l9_b = np.zeros(B, dtype=bool)
            y_bob = 0.0

            for ti in range(T_ep):
                first_np = env.dones() | (ti == 0)
                if first_np.any():
                    prev_stick_np[first_np] = STILL
                    prev_btns_np[first_np] = 0
                raw_ring[ti % 16] = frames

                # Teacher labels EVERY state (classic Ross et al. DAgger!)
                t_pad = teacher.act(frames, first_np)
                t_stick = t_pad[:, 0].astype(np.uint8)
                t_btns = t_pad[:, 1:].astype(np.uint8)
                t_sw = first_np | (prev_stick_np == STILL) | (t_stick != prev_stick_np)

                # Downsample to 120x160 on GPU
                fg = torch.from_numpy(np.ascontiguousarray(frames)).to(dev, non_blocking=True)
                img_120 = (
                    F.interpolate(fg.permute(0, 3, 1, 2).float(), (ENC_H, ENC_W), mode="area")
                    .round()
                    .clamp(0, 255)
                    .to(torch.uint8)
                    .permute(0, 2, 3, 1)
                )

                # Student forward pass (for execution in rounds 2 & 3!)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    first_t = torch.from_numpy(first_np).to(dev)
                    ps_t = torch.from_numpy(prev_stick_np).to(dev, dtype=torch.long)
                    pb_t = torch.from_numpy(prev_btns_np).to(dev, dtype=torch.float32)
                    so = net.step(img_120, ps_t, pb_t, pol0, h_stu, first=first_t)
                    s_stick, _, s_btns, _ = sample_actions(
                        so["stick_logits"], so["sw_logit"], so["btn_logits"], ps_t, allowed_t, first=first_t, temp=0.75
                    )
                h_stu = so["h_gru"].detach()

                ep_imgs_120[ti] = img_120.cpu().numpy()
                ep_t_stick[ti] = t_stick
                ep_t_sw[ti] = t_sw
                ep_t_btns[ti] = t_btns
                ep_p_stick[ti] = prev_stick_np
                ep_p_btns[ti] = prev_btns_np
                ep_firsts[ti] = first_np
                ep_depth[ti] = teacher.eye.prev_d.half().cpu().numpy()
                ep_phi[ti] = teacher.prev_phi.astype(np.float32)
                ep_haz[ti] = teacher.prev_haz.astype(np.float32)

                # Mix teacher vs student execution per body for DAgger coverage
                use_t = (rng.random(B) < beta)
                exec_pad = t_pad.copy()
                s_pad = np.zeros((B, 1 + nb), dtype=np.uint8)
                s_pad[:, 0] = s_stick.cpu().numpy().astype(np.uint8)
                s_pad[:, 1:] = s_btns.cpu().numpy().astype(np.uint8)
                exec_pad[~use_t] = s_pad[~use_t]

                teacher.observe(exec_pad)
                prev_stick_np = exec_pad[:, 0].copy()
                prev_btns_np = exec_pad[:, 1:].copy()

                # Evaluation-only logging & pure-pixel clip harvesting for Stage-2 Qwen4 archive
                tel = env.telem()
                if a.game == "sm64":
                    lv = tel["level"]
                    l6_b |= (lv == 6)
                    m9 = (lv == 9)
                    l9_b |= m9
                    if m9.any():
                        y_bob = max(y_bob, float(tel["y"][m9].max()))

                if ti >= 16 and ti % 45 == 0 and len(seed_clips) < 220:
                    # Pure-pixel brightness/wipe check (H1!)
                    luma = frames.mean(axis=(1, 2, 3))
                    bfrac = (frames.max(axis=-1) < 14).mean(axis=(1, 2))
                    ok_b = np.flatnonzero((luma > 16) & (luma < 245) & (bfrac < 0.45))
                    if len(ok_b) > 0:
                        for cb in rng.choice(ok_b, size=min(2, len(ok_b)), replace=False):
                            cb = int(cb)
                            clip = [
                                raw_ring[(ti - 15) % 16, cb].copy(),
                                raw_ring[(ti - 6) % 16, cb].copy(),
                                raw_ring[ti % 16, cb].copy(),
                            ]
                            # Pure pixel stage guess? Leave stage_hud=NO/YES to FastGpuHud in Stage 2!
                            seed_clips.append(
                                {
                                    "clip": clip,
                                    "phys_4": np.array([0.0, 0.0, -0.1, 0.1], dtype=np.float32),
                                    "meta": f"seed_r{r_i}_t{ti}_b{cb}",
                                }
                            )

                frames = env.step(exec_pad).copy()

            # Slice into T=64 chunks (transpose to (B, T, ...))
            for b_i in range(B):
                for s0 in range(0, T_ep - C + 1, C // 2):
                    s1 = s0 + C
                    chunks.append(
                        {
                            "imgs": ep_imgs_120[s0:s1, b_i].copy(),
                            "t_stick": ep_t_stick[s0:s1, b_i].copy(),
                            "t_sw": ep_t_sw[s0:s1, b_i].copy(),
                            "t_btns": ep_t_btns[s0:s1, b_i].copy(),
                            "p_stick": ep_p_stick[s0:s1, b_i].copy(),
                            "p_btns": ep_p_btns[s0:s1, b_i].copy(),
                            "firsts": ep_firsts[s0:s1, b_i].copy(),
                            "depth": ep_depth[s0:s1, b_i].copy(),
                            "phi": ep_phi[s0:s1, b_i].copy(),
                            "haz": ep_haz[s0:s1, b_i].copy(),
                        }
                    )
            print(
                f"[compile R{r_i+1}/{a.rounds} beta={beta:.2f}] collected {T_ep*B} frames in {time.perf_counter()-t0:.1f}s | "
                f"teacher+mix L6={int(l6_b.sum())}/{B} L9={int(l9_b.sum())}/{B} y_bob={y_bob:.0f} | chunks={len(chunks)} clips={len(seed_clips)}",
                flush=True,
            )
        finally:
            env.close()

        # Train MuTitanNet on accumulated DAgger chunks (exact sequence BPTT + Depth + Phi + LatentDynamics!)
        net.train()
        t_tr = time.perf_counter()
        ls_tot = l_st_tot = l_sw_tot = l_bt_tot = l_dp_tot = l_dy_tot = 0.0
        for st_i in range(int(a.grad_steps)):
            idx = rng.integers(0, len(chunks), size=int(a.batch_size))
            bs = [chunks[int(j)] for j in idx]
            imgs_t = torch.from_numpy(np.stack([c["imgs"] for c in bs])).to(dev, non_blocking=True)
            ts_t = torch.from_numpy(np.stack([c["t_stick"] for c in bs])).to(dev, dtype=torch.long, non_blocking=True)
            tsw_t = torch.from_numpy(np.stack([c["t_sw"] for c in bs])).to(dev, dtype=torch.float32, non_blocking=True)
            tb_t = torch.from_numpy(np.stack([c["t_btns"] for c in bs])).to(dev, dtype=torch.float32, non_blocking=True)
            ps_t = torch.from_numpy(np.stack([c["p_stick"] for c in bs])).to(dev, dtype=torch.long, non_blocking=True)
            pb_t = torch.from_numpy(np.stack([c["p_btns"] for c in bs])).to(dev, dtype=torch.float32, non_blocking=True)
            fi_t = torch.from_numpy(np.stack([c["firsts"] for c in bs])).to(dev, dtype=torch.bool, non_blocking=True)
            dp_t = torch.from_numpy(np.stack([c["depth"] for c in bs])).to(dev, dtype=torch.float32, non_blocking=True)
            ph_t = torch.from_numpy(np.stack([c["phi"] for c in bs])).to(dev, dtype=torch.float32, non_blocking=True)
            hz_t = torch.from_numpy(np.stack([c["haz"] for c in bs])).to(dev, dtype=torch.float32, non_blocking=True)

            # Randomize policy index across ALL 64 Agent57 policies during BC so every policy starts competent!
            pol_r = torch.randint(0, N_POLICIES, (len(bs),), device=dev)
            h0 = net.init_state(len(bs), dev)
            free_sw = (~(fi_t | (ps_t == STILL))).float()

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                fw = net.forward_seq(imgs_t, ps_t, pb_t, pol_r, h0, fi_t)
                # Stick CE on switch steps (plus mild 0.25 weight on held steps so stick_head stays sharp everywhere!)
                ce_all = F.cross_entropy(fw["stick_logits"].float().reshape(-1, 41), ts_t.reshape(-1), reduction="none").reshape(len(bs), C)
                w_st = torch.where(tsw_t > 0.5, torch.ones_like(tsw_t), torch.full_like(tsw_t, 0.25))
                l_st = (ce_all * w_st).sum() / w_st.sum().clamp_min(1.0)

                l_sw_all = F.binary_cross_entropy_with_logits(fw["sw_logit"].float(), tsw_t, reduction="none")
                l_sw = (l_sw_all * free_sw).sum() / free_sw.sum().clamp_min(1.0)

                bt_all = F.binary_cross_entropy_with_logits(fw["btn_logits"].float(), tb_t, reduction="none")
                l_bt = (bt_all * allowed_t.float().view(1, 1, -1)).sum() / (allowed_t.float().sum().clamp_min(1.0) * len(bs) * C)

                l_dp = F.smooth_l1_loss(fw["depth_pred"].float(), dp_t)
                l_ph = F.smooth_l1_loss(fw["phi_pred"].float(), ph_t) + 0.5 * F.binary_cross_entropy_with_logits(fw["haz_logit"].float(), hz_t)

                # Train 5-step LatentDynamics right during Stage-1 compilation!
                h_seq_f = fw["h_seq"].float()
                bi_ar = torch.arange(len(bs), device=dev)
                t0s = torch.randint(0, C - 6, (len(bs),), device=dev)
                h_d = h_seq_f[bi_ar, t0s]
                alive = torch.ones(len(bs), device=dev, dtype=torch.bool)
                l_dy = torch.tensor(0.0, device=dev)
                for kk in range(5):
                    tk, tk1 = t0s + kk, t0s + kk + 1
                    alive = alive & (~fi_t[bi_ar, tk1])
                    h_d, _, hz_lg = net.dyn.step(h_d, ts_t[bi_ar, tk], tb_t[bi_ar, tk])
                    if alive.any():
                        lc, _ = net.dyn.simsiam_loss(h_d[alive], h_seq_f[bi_ar[alive], tk1[alive]])
                        l_dy = l_dy + (lc + 0.2 * F.binary_cross_entropy_with_logits(hz_lg[alive], hz_t[bi_ar[alive], tk[alive]])) / 5.0

                loss = l_st + 0.8 * l_sw + 1.5 * l_bt + 0.5 * l_dp + 0.25 * l_ph + 0.4 * l_dy

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
            opt.step()

            ls_tot += float(loss.detach())
            l_st_tot += float(l_st.detach())
            l_sw_tot += float(l_sw.detach())
            l_bt_tot += float(l_bt.detach())
            l_dp_tot += float(l_dp.detach())
            l_dy_tot += float(l_dy.detach())

        n_g = float(a.grad_steps)
        print(
            f"[compile R{r_i+1}] trained {a.grad_steps} steps in {time.perf_counter()-t_tr:.1f}s | "
            f"st={l_st_tot/n_g:.3f} sw={l_sw_tot/n_g:.3f} bt={l_bt_tot/n_g:.3f} dep={l_dp_tot/n_g:.3f} dyn={l_dy_tot/n_g:.3f}",
            flush=True,
        )

    ck_path = out_dir / "compiled_init.pt"
    torch.save(
        {
            "net": net.clean_state_dict(),
            "update": 0,
            "bh": 0.0,
            "dyn_cos_ema": 0.80,
            "dyn_ready": False,
            "buttons": buttons,
            "keep": keep,
        },
        ck_path,
    )
    torch.save(seed_clips, out_dir / "seed_clips.pt")

    # MANDATORY SOLO FALSIFIER GATE: prove 2.1ms MuTitanArm works SOLO (0 TriEye, 0 LLM) on 8 brand-new seeds!
    ev = eval_frozen(
        ck_path,
        out_dir,
        "solo_compiled",
        a.game,
        buttons,
        keep,
        bodies=8,
        ticks=2400,
        seed=a.seed + 55555,
        use_search=False,
    )
    print(f"[SOLO GATE compiled_init.pt] {json.dumps(ev)}", flush=True)
    (out_dir / "gate.json").write_text(json.dumps(ev, indent=2))


if __name__ == "__main__":
    main()
