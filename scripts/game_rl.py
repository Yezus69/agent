import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from couch import adapter
from couch.adapter.base import STICK
from couch.brain.embodied import EmbodiedBrain, EpisodicViewMemory
from couch.brain.eye import DualEye
from couch.configs import load as load_cfg

STILL = STICK["center"]


class PixelSenses:
    """Thin H1-strict wrapper turning raw RGB frames into universal (objective, progress, hurt, death) counts."""

    def __init__(self, game, n, dev):
        self.game, self.n, self.dev = game, int(n), dev
        if game == "doom":
            from couch.adapter.doom_senses import DoomEventTracker, DoomHudReader, HURT, OBJECTIVE, PROGRESS
            self.hud = DoomHudReader()
            self.tracker = DoomEventTracker(self.n)
            self.OBJ, self.PROG, self.HURT = OBJECTIVE, PROGRESS, HURT
        elif game == "sm64":
            from couch.adapter.sm64_senses import HURT, OBJECTIVE, PROGRESS, Senses
            self.sm64 = Senses(self.n, str(dev))
            self.OBJ, self.PROG, self.HURT = OBJECTIVE, PROGRESS, HURT
            self.start = np.zeros(self.n, np.int64)
        else:
            raise ValueError(f"unsupported game: {game}")

    def step(self, t, frames, first):
        r_ev = np.zeros(self.n, np.float32)
        deaths = np.zeros(self.n, bool)
        if self.game == "doom":
            rd = self.hud(frames)
            tr = self.tracker.step(t, rd, first)
            for _, b in tr["deaths"]:
                deaths[b] = True
                r_ev[b] -= 1.5
            for _, b, kind, amt in tr["events"]:
                if kind == self.OBJ:
                    r_ev[b] += 5.0 * min(float(amt), 3.0)
                elif kind == self.PROG:
                    r_ev[b] += 0.4 * min(float(amt), 2.0)
                elif kind == self.HURT:
                    r_ev[b] -= 0.4 * min(float(amt), 2.0)
            lit = (~rd["dark"]) & (~rd["dead"])
            return r_ev, deaths, lit
        else:
            self.start = np.where(first, t, self.start)
            out = self.sm64.look(t, frames, first, self.start)
            for _, b in out["deaths"]:
                deaths[b] = True
                r_ev[b] -= 1.5
            for _, b, kind, amt in out["events"]:
                if kind == self.OBJ:
                    r_ev[b] += 20.0 * min(float(amt), 2.0)
                elif kind == self.PROG:
                    r_ev[b] += 0.8 * min(float(amt), 2.0)
                elif kind == self.HURT:
                    r_ev[b] -= 0.4 * min(float(amt), 2.0)
            return r_ev, deaths, np.asarray(out["lit"], bool)


def make_env(game, n, out_dir, seed, gpu_id):
    buttons = tuple(adapter.game(game).BUTTONS)
    keep = set(load_cfg(game)["action_buttons"])
    allowed = np.array([b in keep for b in buttons], bool)
    if game == "doom":
        from couch.adapter.doom_senses import DoomPlayFleet
        env = DoomPlayFleet(n, out_dir / "sims", seed, shards=min(8, n))
        warmup = 35
    elif game == "sm64":
        from couch.adapter.fleet import make
        env = make(n, out_dir / "sims", seed, shards=min(8, n), buttons=buttons, prefix=(0, 0), gpus=(gpu_id,), restart_every=2400)
        warmup = 15
    else:
        raise ValueError(f"unsupported game: {game}")
    return env, buttons, allowed, warmup


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--game", required=True, choices=("doom", "sm64"))
    p.add_argument("--out", required=True)
    p.add_argument("--resume", default="")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--bodies", type=int, default=16)
    p.add_argument("--rollout", type=int, default=128)
    p.add_argument("--minutes", type=float, default=15.0)
    p.add_argument("--updates", type=int, default=0)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--minibatch", type=int, default=8)
    p.add_argument("--gamma", type=float, default=0.985)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--ent-coef", type=float, default=0.008)
    p.add_argument("--btn-ent-coef", type=float, default=0.001)
    p.add_argument("--aux-coef", type=float, default=0.15)
    p.add_argument("--hs-coef", type=float, default=0.05)
    p.add_argument("--novel-coef", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=7001)
    p.add_argument("--save-every", type=int, default=10)
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))

    dev = torch.device(args.device)
    gpu_id = dev.index or 0
    torch.cuda.set_device(dev)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    B, T = args.bodies, args.rollout
    env, buttons, allowed_np, warmup = make_env(args.game, B, out, args.seed, gpu_id)
    nb = len(buttons)
    allowed_9 = np.zeros(9, bool)
    allowed_9[:nb] = allowed_np
    allowed_t = torch.tensor(allowed_9, device=dev, dtype=torch.bool)

    ck = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
    cfg = ck["brain_cfg"] if ck else {"d_vis": 128, "d": 384, "layers": 4, "heads": 6, "L": 128, "n_buttons": 9}
    eye_sd = ck.get("eye") if ck else None
    eye = DualEye(dev, n_streams=B, hw=128, clip_t=4, d=128, seed=int(eye_sd["seed"]) if eye_sd else 0, n0=1.0, graph=False, chunk=B)
    if eye_sd:
        eye.load_state_dict(eye_sd)
        # Cold-start StreamNorm for real game domain (keep fixed orthogonal projections R_s, R_m)
        eye.norm_s.pn.zero_(); eye.norm_s.pmean.zero_(); eye.norm_s.psq.zero_()
        eye.norm_m.pn.zero_(); eye.norm_m.pmean.zero_(); eye.norm_m.psq.zero_()
        eye.reset()

    brain = EmbodiedBrain(**cfg).to(dev)
    if ck:
        brain.load_state_dict(ck["brain"])
        print(f"[game_rl] loaded weights from {args.resume}", flush=True)
    else:
        print("[game_rl] starting from scratch (Day-0 random brain weights)", flush=True)

    opt = torch.optim.AdamW(brain.parameters(), lr=args.lr, eps=1e-5, weight_decay=1e-4)
    senses = PixelSenses(args.game, B, dev)
    mem = EpisodicViewMemory(B, cap=192, d=128, device=dev)
    st = brain.new_stream(B, device=dev, dtype=torch.bfloat16)

    still_np = np.zeros((B, 1 + nb), np.uint8)
    still_np[:, 0] = STILL
    frames = env.initial_frames().copy()
    for _ in range(warmup):
        eye.step(frames, new=None, update_norm=True)
        frames = env.step(still_np).copy()

    first = np.ones(B, bool)
    prev_pad = torch.zeros(B, 1 + 9, dtype=torch.long, device=dev)
    prev_pad[:, 0] = STILL
    seg_id = torch.ones(B, dtype=torch.long, device=dev)
    next_seg = B + 1
    zeros_g = torch.zeros(B, 64, 128, dtype=torch.float32, device=dev)
    zeros_hg = torch.zeros(B, dtype=torch.float32, device=dev)

    b_S = torch.empty(B, T, 64, 128, dtype=torch.float16, device=dev)
    b_M = torch.empty(B, T, 64, 128, dtype=torch.float16, device=dev)
    b_V = torch.empty(B, T, 64, 128, dtype=torch.float16, device=dev)
    b_ppad = torch.empty(B, T, 1 + 9, dtype=torch.long, device=dev)
    b_pad = torch.empty(B, T, 1 + 9, dtype=torch.long, device=dev)
    b_sense = torch.empty(B, T, 6, dtype=torch.float32, device=dev)
    b_seg = torch.empty(B, T, dtype=torch.long, device=dev)
    b_logp = torch.empty(B, T, dtype=torch.float32, device=dev)
    b_val = torch.empty(B, T, dtype=torch.float32, device=dev)
    b_rew = torch.empty(B, T, dtype=torch.float32, device=dev)
    b_done = torch.empty(B, T, dtype=torch.bool, device=dev)
    b_dstep = torch.empty(B, T, dtype=torch.float32, device=dev)

    t_global = 0
    upd = 0
    t_start = time.time()
    max_s = args.minutes * 60.0 if args.minutes > 0 else 1e12

    # Eval-only telemetry trackers (NEVER read by policy or reward!)
    prev_tel = env.telem().copy()
    tot_frags, tot_hits, tot_dmg, tot_pickups = 0, 0, 0, 0
    tot_castle, tot_bob, tot_stars = 0, 0, 0

    try:
        while (args.updates <= 0 or upd < args.updates) and (time.time() - t_start < max_s):
            t_u0 = time.perf_counter()
            brain.eval()
            u_rew, u_nov, u_ev, u_deaths = 0.0, 0.0, 0.0, 0
            u_cells = [set() for _ in range(B)]
            u_min_z = 1e9
            u_max_y = -1e9
            u_frags, u_hits, u_dmg = 0, 0, 0

            with torch.no_grad():
                for t in range(T):
                    fst_t = torch.as_tensor(first, device=dev, dtype=torch.bool)
                    if bool(fst_t.any()):
                        fi = fst_t.nonzero().squeeze(1)
                        mem.reset(fst_t)
                        prev_pad[fi] = 0
                        prev_pad[fi, 0] = STILL
                        seg_id[fi] = torch.arange(next_seg, next_seg + len(fi), device=dev)
                        next_seg += len(fi)
                    # Periodically clear episodic memory every 800 ticks so long lives keep exploring
                    if t_global > 0 and (t_global % 800 == 0):
                        mem.reset()

                    S, M, V = eye.step(frames, new=None if (t_global == 0) else fst_t, update_norm=True)
                    r_ev_np, death_np, lit_np = senses.step(t_global, frames, first)
                    store_now = torch.full((B,), (t_global % 4 == 0), device=dev, dtype=torch.bool) & torch.as_tensor(lit_np, device=dev)
                    old_ptr, old_cnt = mem.ptr.clone(), mem.count.clone()
                    d_step, d_novel = mem.step(S, V, store=store_now, add_thresh=0.22)
                    wrote = (mem.ptr != old_ptr) | (mem.count != old_cnt)

                    if t > 0:
                        btn_cost = 0.002 * (b_pad[:, t - 1, 1:] > 0).float().sum(-1)
                        r_nov = torch.where(wrote & (~fst_t), (d_novel - 0.15).clamp(0.0, 1.0) * args.novel_coef, torch.zeros_like(d_novel))
                        r_ev = torch.as_tensor(r_ev_np, device=dev, dtype=torch.float32)
                        r_tot = torch.where(fst_t, torch.zeros_like(r_nov), r_nov + r_ev - btn_cost)
                        b_rew[:, t - 1] = r_tot
                        b_done[:, t - 1] = fst_t | torch.as_tensor(death_np, device=dev)
                        u_rew += float(r_tot.sum()); u_nov += float(r_nov.sum()); u_ev += float(r_ev.sum())
                        u_deaths += int(death_np.sum())

                    sense = torch.stack([d_step, d_novel, zeros_hg, zeros_hg, zeros_hg, fst_t.float()], -1)
                    with torch.autocast("cuda", torch.bfloat16):
                        _, sl, bl, val = brain.step(st, S, M, V, zeros_g, zeros_g, zeros_hg, prev_pad, sense, new=fst_t)
                    pad, logp = brain.sample_pad(sl, bl, allowed=allowed_t)

                    b_S[:, t] = S.half(); b_M[:, t] = M.half(); b_V[:, t] = V.half()
                    b_ppad[:, t] = prev_pad; b_pad[:, t] = pad
                    b_sense[:, t] = sense; b_seg[:, t] = seg_id
                    b_logp[:, t] = logp; b_val[:, t] = val; b_dstep[:, t] = d_step

                    pad_np = pad[:, :1 + nb].cpu().numpy().astype(np.uint8)
                    frames = env.step(pad_np).copy()
                    first = env.dones().copy()
                    prev_pad = pad
                    t_global += 1

                    # Eval-only telemetry stats
                    tel = env.telem()
                    if args.game == "doom":
                        df = np.maximum(0, tel["frags"] - prev_tel["frags"])
                        dh = np.maximum(0, tel["hits"] - prev_tel["hits"])
                        dd = np.maximum(0, tel["damage"] - prev_tel["damage"])
                        u_frags += int(df.sum()); u_hits += int(dh.sum()); u_dmg += int(dd.sum())
                        tot_frags += int(df.sum()); tot_hits += int(dh.sum()); tot_dmg += int(dd.sum())
                        for bi in range(B):
                            if tel["dead"][bi] == 0:
                                u_cells[bi].add((int(tel["x"][bi] // 128), int(tel["y"][bi] // 128)))
                    else:
                        for bi in range(B):
                            lv = int(tel["level"][bi])
                            if lv == 16:
                                u_min_z = min(u_min_z, float(tel["z"][bi]))
                            if lv == 6 and prev_tel["level"][bi] != 6:
                                tot_castle += 1
                            if lv == 9 and prev_tel["level"][bi] != 9:
                                tot_bob += 1
                            if lv == 9:
                                u_max_y = max(u_max_y, float(tel["y"][bi]))
                            if lv != 1:
                                u_cells[bi].add((lv, int(tel["x"][bi] // 250), int(tel["z"][bi] // 250)))
                        tot_stars = max(tot_stars, int(tel["stars"].max()))
                    prev_tel = tel.copy()

                b_rew[:, T - 1] = 0.0
                b_done[:, T - 1] = torch.as_tensor(first, device=dev)
                next_val = torch.where(b_done[:, T - 1], torch.zeros(B, device=dev), b_val[:, T - 1])
                adv = torch.zeros(B, T, device=dev)
                last_gae = torch.zeros(B, device=dev)
                for t in reversed(range(T)):
                    nv = next_val if t == T - 1 else b_val[:, t + 1]
                    nt = (~b_done[:, t]).float()
                    delta = b_rew[:, t] + args.gamma * nv * nt - b_val[:, t]
                    last_gae = delta + args.gamma * args.gae_lambda * nt * last_gae
                    adv[:, t] = last_gae
                ret = adv + b_val
                adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)

            # PPO + Aux update
            brain.train()
            ent_s_l, ent_b_l, vf_l, inv_a = [], [], [], []
            zG = torch.zeros(args.minibatch, T, 64, 128, dtype=torch.float16, device=dev)
            zhg = torch.zeros(args.minibatch, T, dtype=torch.float32, device=dev)
            for _ in range(args.epochs):
                perm = torch.randperm(B, device=dev)
                for i0 in range(0, B, args.minibatch):
                    idx = perm[i0:i0 + args.minibatch]
                    m = len(idx)
                    with torch.autocast("cuda", torch.bfloat16):
                        h, vis, sl, bl, val = brain.forward_seq(
                            b_S[idx], b_M[idx], b_V[idx], zG[:m], zG[:m], zhg[:m],
                            b_ppad[idx], b_sense[idx], b_seg[idx],
                        )
                        new_lp, ent_s, ent_b = brain.eval_pad(sl, bl, b_pad[idx], allowed=allowed_t)
                        ratio = (new_lp - b_logp[idx]).exp()
                        a_mb = adv_n[idx]
                        l_pg = -torch.minimum(ratio * a_mb, ratio.clamp(1 - args.clip, 1 + args.clip) * a_mb).mean()
                        l_vf = 0.5 * F.smooth_l1_loss(val, ret[idx])
                        l_ent = -(args.ent_coef * ent_s.mean() + args.btn_ent_coef * ent_b.mean())
                        l_inv, l_fwd, iacc = brain.aux_losses(h, vis, b_pad[idx], b_M[idx], b_dstep[idx], b_seg[idx])
                        loss = l_pg + args.vf_coef * l_vf + l_ent + args.aux_coef * (l_inv + l_fwd)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(brain.parameters(), 1.0)
                    opt.step()
                    ent_s_l.append(float(ent_s.detach().mean())); ent_b_l.append(float(ent_b.detach().mean()))
                    vf_l.append(float(l_vf.detach())); inv_a.append(float(iacc.detach()))

            upd += 1
            bh = (upd * B * T) / 36000.0
            fps = (B * T) / max(time.perf_counter() - t_u0, 1e-6)
            row = {
                "upd": upd, "bh": round(bh, 3), "min": round((time.time() - t_start) / 60, 2), "fps": round(fps, 1),
                "rew": round(u_rew / (B * T), 4), "r_nov": round(u_nov / (B * T), 4), "r_ev": round(u_ev / (B * T), 4),
                "deaths": u_deaths, "cells": round(float(np.mean([len(c) for c in u_cells])), 2),
                "ent_s": round(float(np.mean(ent_s_l)), 3), "ent_b": round(float(np.mean(ent_b_l)), 3),
                "inv_acc": round(float(np.mean(inv_a)), 3), "vf": round(float(np.mean(vf_l)), 4),
            }
            if args.game == "doom":
                row.update(u_frags=u_frags, u_hits=u_hits, u_dmg=u_dmg, tot_frags=tot_frags, tot_hits=tot_hits, tot_dmg=tot_dmg)
            else:
                row.update(castle=tot_castle, bob=tot_bob, stars=tot_stars,
                           min_z=round(u_min_z, 1) if u_min_z < 1e8 else None,
                           max_y=round(u_max_y, 1) if u_max_y > -1e8 else None)
            line = json.dumps(row)
            print(line, flush=True)
            with open(out / "log.jsonl", "a") as fh:
                fh.write(line + "\n")

            if upd % args.save_every == 0:
                ck_out = {"brain": brain.state_dict(), "brain_cfg": brain.cfg, "eye": eye.state_dict(),
                          "update": upd, "bh": bh, "game": args.game, "resume": args.resume}
                torch.save(ck_out, out / "latest.pt")
                torch.save(ck_out, out / f"ckpt_u{upd:04d}.pt")
    finally:
        env.close()

    ck_out = {"brain": brain.state_dict(), "brain_cfg": brain.cfg, "eye": eye.state_dict(),
              "update": upd, "bh": (upd * B * T) / 36000.0, "game": args.game, "resume": args.resume}
    torch.save(ck_out, out / "latest.pt")
    torch.save(ck_out, out / "final.pt")
    print(f"[done] saved {out / 'final.pt'}", flush=True)


if __name__ == "__main__":
    main()
