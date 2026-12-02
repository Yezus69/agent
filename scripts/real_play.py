import argparse
import copy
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
from couch.brain.embodied import EmbodiedBrain, EpisodicViewMemory, N_SENSE, cell_to_xy, cross_mnn_sim
from couch.brain.eye import DualEye
from couch.brain.graph import EpisodicWaypointGraph
from couch.brain.replay import FrontierReplayBuffer
from couch.brain.teacher import FrontierTeacher
from couch.configs import load as load_cfg

STILL = STICK["center"]


class PixelSenses:
    """Thin H1-strict wrapper turning raw RGB frames into universal (objective, progress, hurt, death, lit) counts."""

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
                    r_ev[b] += 6.0 * min(float(amt), 3.0)
                elif kind == self.PROG:
                    r_ev[b] += 0.5 * min(float(amt), 2.0)
                elif kind == self.HURT:
                    r_ev[b] -= 0.4 * min(float(amt), 2.0)
            lit = (~rd["dark"]) & (~rd["dead"])
            return r_ev, deaths, lit, rd["dark"]
        else:
            self.start = np.where(first, t, self.start)
            out = self.sm64.look(t, frames, first, self.start)
            evs = list(out["events"]) + list(self.sm64.late(t))
            for _, b in out["deaths"]:
                deaths[b] = True
                r_ev[b] -= 1.5
            for _, b, kind, amt in evs:
                if kind == self.OBJ:
                    r_ev[b] += 25.0 * min(float(amt), 2.0)
                elif kind == self.PROG:
                    r_ev[b] += 1.0 * min(float(amt), 2.0)
                elif kind == self.HURT:
                    r_ev[b] -= 0.4 * min(float(amt), 2.0)
            lit = np.asarray(out["lit"], bool)
            dark = ~lit
            return r_ev, deaths, lit, dark


def make_env(game, n, out_dir, seed, gpu_id, restart_every=3600):
    buttons = tuple(adapter.game(game).BUTTONS)
    keep = set(load_cfg(game)["action_buttons"])
    allowed = np.array([b in keep for b in buttons], bool)
    if game == "doom":
        from couch.adapter.doom_senses import DoomPlayFleet
        env = DoomPlayFleet(n, out_dir / "sims", seed, shards=min(8, n))
        warmup = 35
    elif game == "sm64":
        from couch.adapter.fleet import make
        env = make(n, out_dir / "sims", seed, shards=min(8, n), buttons=buttons, prefix=(15, 25), gpus=(gpu_id,), restart_every=restart_every)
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
    p.add_argument("--minutes", type=float, default=20.0)
    p.add_argument("--updates", type=int, default=0)
    p.add_argument("--lr", type=float, default=1.2e-4)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--minibatch", type=int, default=8)
    p.add_argument("--gamma", type=float, default=0.988)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--ent-coef", type=float, default=0.002)
    p.add_argument("--btn-ent-coef", type=float, default=0.0008)
    p.add_argument("--jerk-coef", type=float, default=0.0)
    p.add_argument("--aux-coef", type=float, default=0.15)
    p.add_argument("--prox-coef", type=float, default=0.20)
    p.add_argument("--crl-coef", type=float, default=0.15)
    p.add_argument("--distill-coef", type=float, default=0.35)
    p.add_argument("--kl-anchor", type=float, default=0.0)
    p.add_argument("--reset-btn-head", action="store_true")
    p.add_argument("--teacher-jitter", type=float, default=0.0)
    p.add_argument("--novel-coef", type=float, default=1.4)
    p.add_argument("--graph-frac", type=float, default=0.5)
    p.add_argument("--teacher-calls", type=int, default=5)
    p.add_argument("--seed", type=int, default=7201)
    p.add_argument("--save-every", type=int, default=20)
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
    rng = np.random.default_rng(args.seed)

    B, T = args.bodies, args.rollout
    env, buttons, allowed_np, warmup = make_env(args.game, B, out, args.seed, gpu_id)
    nb = len(buttons)
    allowed_9 = np.zeros(9, bool)
    allowed_9[:nb] = allowed_np
    allowed_t = torch.tensor(allowed_9, device=dev, dtype=torch.bool)

    ck = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
    cfg = ck["brain_cfg"] if ck else {"d_vis": 128, "d": 384, "layers": 4, "heads": 6, "L": 128, "n_buttons": 9}
    eye_sd = ck.get("eye") if ck else None
    eye = DualEye(dev, n_streams=B, hw=128, clip_t=4, d=128, seed=int(eye_sd["seed"]) if eye_sd else 0, graph=False, chunk=B)
    if eye_sd:
        eye.load_state_dict(eye_sd)

    brain = EmbodiedBrain(**cfg).to(dev)
    if ck:
        brain.load_state_dict(ck["brain"])
        if args.reset_btn_head:
            # New game -> new button semantics (A=Jump/Talk in SM64, A=Fire in Doom): keep full visual-motor brain, refresh button head!
            torch.nn.init.normal_(brain.pi_btn.weight, std=0.01)
            torch.nn.init.constant_(brain.pi_btn.bias, -1.4)
        print(f"[real_play] loaded Age-8 weights from {args.resume} (reset_btn_head={args.reset_btn_head})", flush=True)
    else:
        print("[real_play] starting from scratch (Day-0 random brain weights)", flush=True)

    # Optional KL anchor (only on stick mu if enabled; NEVER handcuffs button head or logstd!)
    anchor = copy.deepcopy(brain).eval().requires_grad_(False) if (ck and args.kl_anchor > 0) else None
    opt = torch.optim.AdamW(brain.parameters(), lr=args.lr, eps=1e-5, weight_decay=1e-4)
    senses = PixelSenses(args.game, B, dev)
    mem = EpisodicViewMemory(B, cap=384, d=128, device=dev)  # NON-RESETTING across a life!
    graph = EpisodicWaypointGraph(B, cap=1536, d=128, device=dev) if args.graph_frac > 0 else None
    replay = FrontierReplayBuffer(cap=64)
    teacher = FrontierTeacher(args.game, out, max_calls=args.teacher_calls, jitter_min=args.teacher_jitter) if (graph and args.teacher_calls > 0) else None

    # Half of bodies (graph_bodies) use Waypoint Graph return-to-frontier -> explore; half run pure goal-free!
    n_graph_b = int(round(B * args.graph_frac)) if graph else 0
    st = brain.new_stream(B, device=dev, dtype=torch.bfloat16)

    still_np = np.zeros((B, 1 + nb), np.uint8)
    still_np[:, 0] = STILL
    frames = env.initial_frames().copy()
    for _ in range(warmup):
        eye.step(frames, new=None)
        frames = env.step(still_np).copy()

    first = np.ones(B, bool)
    prev_pad = torch.zeros(B, 1 + 9, dtype=torch.long, device=dev)
    prev_pad[:, 0] = STILL
    prev_xy = torch.zeros(B, 2, dtype=torch.float32, device=dev)
    seg_id = torch.ones(B, dtype=torch.long, device=dev)
    next_seg = B + 1
    g_s = torch.zeros(B, 64, 128, dtype=torch.float32, device=dev)
    g_v = torch.zeros(B, 64, 128, dtype=torch.float32, device=dev)
    has_goal = torch.zeros(B, dtype=torch.float32, device=dev)
    prev_pblend = torch.zeros(B, dtype=torch.float32, device=dev)
    prev_wp = np.full(B, -1, dtype=np.int64)
    explore_left = np.zeros(B, dtype=np.int64)
    was_dark = np.zeros(B, dtype=bool)

    b_S = torch.empty(B, T, 64, 128, dtype=torch.float16, device=dev)
    b_M = torch.empty(B, T, 64, 128, dtype=torch.float16, device=dev)
    b_V = torch.empty(B, T, 64, 128, dtype=torch.float16, device=dev)
    b_Gs = torch.empty(B, T, 64, 128, dtype=torch.float16, device=dev)
    b_Gv = torch.empty(B, T, 64, 128, dtype=torch.float16, device=dev)
    b_hg = torch.empty(B, T, dtype=torch.float32, device=dev)
    b_ppad = torch.empty(B, T, 1 + 9, dtype=torch.long, device=dev)
    b_pad = torch.empty(B, T, 1 + 9, dtype=torch.long, device=dev)
    b_u = torch.empty(B, T, 2, dtype=torch.float32, device=dev)
    b_xy = torch.empty(B, T, 2, dtype=torch.float32, device=dev)
    b_keep = torch.empty(B, T, dtype=torch.float32, device=dev)
    b_sense = torch.empty(B, T, N_SENSE, dtype=torch.float32, device=dev)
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

    # Eval-only telemetry trackers (NEVER read by policy, graph, teacher, or reward!)
    prev_tel = env.telem().copy()
    tot_frags, tot_hits, tot_dmg = 0, 0, 0
    tot_castle, tot_paint, tot_bob, tot_stars = 0, 0, 0, 0

    try:
        while (args.updates <= 0 or upd < args.updates) and (time.time() - t_start < max_s):
            t_u0 = time.perf_counter()
            brain.eval()
            u_rew, u_nov, u_ev, u_deaths, u_wp_arr = 0.0, 0.0, 0.0, 0, 0
            u_cells = [set() for _ in range(B)]
            u_min_z, u_max_y = 1e9, -1e9
            u_frags, u_hits, u_dmg = 0, 0, 0
            # Per-body pure-pixel progress score for Prioritized Frontier Replay (ZERO telemetry!)
            win_ev = np.zeros(B, np.float32)
            win_new_nodes = np.zeros(B, np.float32)
            win_max_depth = np.zeros(B, np.float32)
            win_arrived = np.zeros(B, np.float32)
            win_teacher_hit = np.zeros(B, np.float32)

            with torch.no_grad():
                for t in range(T):
                    fst_t = torch.as_tensor(first, device=dev, dtype=torch.bool)
                    if bool(fst_t.any()):
                        fi = fst_t.nonzero().squeeze(1)
                        mem.reset(fst_t)
                        has_goal[fi] = 0.0
                        prev_pblend[fi] = 0.0
                        prev_pad[fi] = 0
                        prev_pad[fi, 0] = STILL
                        prev_xy[fi] = 0.0
                        seg_id[fi] = torch.arange(next_seg, next_seg + len(fi), device=dev)
                        next_seg += len(fi)
                        for bi in fi.cpu().tolist():
                            prev_wp[bi] = -1
                            explore_left[bi] = 0
                            was_dark[bi] = False

                    S, M, V = eye.step(frames, new=None if (t_global == 0) else fst_t)
                    r_ev_np, death_np, lit_np, dark_np = senses.step(t_global, frames, first)
                    emerged_np = (~first) & was_dark & (~dark_np)
                    was_dark = dark_np.copy()

                    store_now = torch.full((B,), (t_global % 4 == 0), device=dev, dtype=torch.bool) & torch.as_tensor(lit_np, device=dev)
                    old_ptr, old_cnt = mem.ptr.clone(), mem.count.clone()
                    d_step, d_novel = mem.step(S, V, store=store_now, add_thresh=0.14)
                    wrote = (mem.ptr != old_ptr) | (mem.count != old_cnt)

                    # Update universal EpisodicWaypointGraph every 10 ticks (pixels-only!)
                    r_graph = np.zeros(B, np.float32)
                    if graph is not None and (t_global % 10 == 0 or bool(first.any()) or bool(emerged_np.any())):
                        cur_nodes, _, _, new_nids = graph.observe_batch(
                            t_global, S, V, frames, dark_np, first, brain.prox, allow_add=True
                        )
                        for b in range(B):
                            nid = int(cur_nodes[b])
                            if nid >= 0:
                                win_max_depth[b] = max(win_max_depth[b], float(graph.scene_depth[nid]))
                                if graph.teacher_score[nid] > 0:
                                    win_teacher_hit[b] = max(win_teacher_hit[b], float(graph.teacher_score[nid]))
                        if new_nids:
                            # Credit bodies that discovered brand-new places in the global graph!
                            for b in range(B):
                                if graph.last_node[b] in new_nids:
                                    win_new_nodes[b] += 1.0 + float(graph.scene_depth[graph.last_node[b]])
                                    r_graph[b] += 0.6 + 0.8 * float(graph.scene_depth[graph.last_node[b]])

                        # Navigate graph-guided bodies along shortest local waypoint chains!
                        for b in range(n_graph_b):
                            if dark_np[b]:
                                continue
                            if explore_left[b] > 0:
                                explore_left[b] -= 10
                                has_goal[b] = 0.0
                                if explore_left[b] <= 0:
                                    graph.finish_frontier_explore(b)
                            if explore_left[b] <= 0:
                                if not graph.plans[b]:
                                    graph.assign_plan(b, int(graph.last_node[b]), rng=rng)
                                hg_b, gs_b, gv_b, arr = graph.step_navigation(b, S[b], V[b], int(cur_nodes[b]), brain.prox, rng=rng)
                                if arr:
                                    u_wp_arr += 1
                                    win_arrived[b] += 1.0
                                    dst_id = graph.target_node[b]
                                    t_bonus = max(0.0, float(graph.teacher_score[dst_id])) if dst_id >= 0 else 0.0
                                    if t_bonus > 0.0:
                                        win_teacher_hit[b] = max(win_teacher_hit[b], t_bonus)
                                    r_graph[b] += 2.0 + 1.5 * t_bonus
                                    has_goal[b] = 0.0
                                    prev_wp[b] = -1
                                    prev_pad[b, 0] = STILL
                                    explore_left[b] = 60  # Explore freely AT the frontier for 6 seconds!
                                elif hg_b:
                                    cur_wp = int(graph.plans[b][0]) if graph.plans[b] else -1
                                    g_s[b] = gs_b
                                    g_v[b] = gv_b
                                    has_goal[b] = 1.0
                                    if cur_wp != prev_wp[b]:
                                        prev_wp[b] = cur_wp
                                        prev_pad[b, 0] = STILL  # force fresh directional choice on new waypoint!
                                        pp0 = torch.sigmoid(brain.prox(S[b:b + 1], V[b:b + 1], gs_b[None], gv_b[None]))[0]
                                        cc0 = cross_mnn_sim(V[b:b + 1], gv_b[None])[0]
                                        prev_pblend[b] = 0.65 * pp0 + 0.35 * cc0
                                else:
                                    has_goal[b] = 0.0
                                    prev_wp[b] = -1

                    hg_mask = has_goal > 0.5
                    cmnn = torch.where(hg_mask, cross_mnn_sim(V, g_v), torch.zeros(B, device=dev))
                    prox_p = torch.where(hg_mask, torch.sigmoid(brain.prox(S, V, g_s, g_v)), torch.zeros(B, device=dev))
                    p_blend = 0.65 * prox_p + 0.35 * cmnn
                    d_pb = torch.where(hg_mask & (~fst_t), p_blend - prev_pblend, torch.zeros(B, device=dev))
                    prev_pblend = torch.where(hg_mask, p_blend, torch.zeros(B, device=dev))

                    if t > 0:
                        btn_cost = 0.001 * (b_pad[:, t - 1, 1:] > 0).float().sum(-1)
                        d_xy2 = (b_xy[:, t - 1] - (b_xy[:, t - 2] if t >= 2 else prev_xy)).pow(2).sum(-1)
                        jerk_cost = torch.where(d_step >= 0.015, args.jerk_coef * d_xy2, torch.zeros_like(d_xy2))
                        r_nov = torch.where(wrote & (~fst_t), (d_novel - 0.08).clamp(0.0, 0.6) * args.novel_coef * 3.0, torch.zeros_like(d_novel))
                        r_ev = torch.as_tensor(r_ev_np + r_graph, device=dev, dtype=torch.float32)
                        r_goal = (6.0 * d_pb).clamp(-1.0, 1.0)
                        hg_prev = b_hg[:, t - 1]
                        r_tot = torch.where(fst_t, torch.zeros_like(r_nov),
                                            (1.0 - hg_prev) * r_nov + hg_prev * r_goal + r_ev - btn_cost - jerk_cost)
                        b_rew[:, t - 1] = r_tot
                        b_done[:, t - 1] = fst_t | torch.as_tensor(death_np, device=dev)
                        u_rew += float(r_tot.sum()); u_nov += float(r_nov.sum()); u_ev += float(r_ev.sum())
                        u_deaths += int(death_np.sum())
                        win_ev += np.maximum(0.0, r_ev_np)

                    pain_t = torch.as_tensor((death_np | (r_ev_np < -0.1)).astype(np.float32), device=dev)
                    nl_t = torch.as_tensor((first | emerged_np).astype(np.float32), device=dev)
                    sense = torch.stack([d_step, d_novel, cmnn, prox_p, d_pb, has_goal, pain_t, nl_t], -1)

                    # NOTE: Do NOT reset KV stream `st` on death inside same world — ONLY on `first` (full reset)!
                    with torch.autocast("cuda", torch.bfloat16):
                        _, hl, mu, logstd, bl, val = brain.step(st, S, M, V, g_s, g_v, has_goal, prev_pad, sense, new=fst_t)
                    pad, u_act, xy_act, keep_act, logp = brain.sample_pad(hl, mu, logstd, bl, prev_stick=prev_pad[:, 0], allowed=allowed_t)

                    b_S[:, t] = S.half(); b_M[:, t] = M.half(); b_V[:, t] = V.half()
                    b_Gs[:, t] = g_s.half(); b_Gv[:, t] = g_v.half(); b_hg[:, t] = has_goal
                    b_ppad[:, t] = prev_pad; b_pad[:, t] = pad
                    b_u[:, t] = u_act; b_xy[:, t] = xy_act; b_keep[:, t] = keep_act
                    b_sense[:, t] = sense; b_seg[:, t] = seg_id
                    b_logp[:, t] = logp; b_val[:, t] = val; b_dstep[:, t] = d_step

                    pad_np = pad[:, :1 + nb].cpu().numpy().astype(np.uint8)
                    frames = env.step(pad_np).copy()
                    first = env.dones().copy()
                    prev_pad = pad
                    prev_xy = xy_act
                    t_global += 1

                    # Eval-only telemetry stats (NEVER fed to learner/graph/teacher/replay!)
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
                            plv = int(prev_tel["level"][bi])
                            if lv == 16:
                                u_min_z = min(u_min_z, float(tel["z"][bi]))
                            if lv == 6 and plv != 6:
                                tot_castle += 1
                            if lv == 6 and float(tel["x"][bi]) < -800 and float(tel["z"][bi]) < 1500:
                                tot_paint += 1
                            if lv == 9 and plv != 9:
                                tot_bob += 1
                            if lv == 9:
                                u_max_y = max(u_max_y, float(tel["y"][bi]))
                            if lv != 1:
                                u_cells[bi].add((lv, int(tel["x"][bi] // 250), int(tel["z"][bi] // 250)))
                        tot_stars = max(tot_stars, int(tel["stars"].max()))
                    prev_tel = tel.copy()

                # Add pixel-only frontier/breakthrough windows into Prioritized Replay for goal-free distillation!
                for b in range(B):
                    prio = float(win_ev[b] * 2.0 + win_new_nodes[b] * 1.5 + win_max_depth[b] * 3.0 + win_arrived[b] * 1.5 + win_teacher_hit[b] * 2.5)
                    if prio >= 1.5:
                        replay.add(prio, {
                            "S": b_S[b], "M": b_M[b], "V": b_V[b], "ppad": b_ppad[b], "pad": b_pad[b],
                            "u": b_u[b], "keep": b_keep[b], "sense": b_sense[b], "seg": b_seg[b], "dstep": b_dstep[b],
                        })

                # Bootstrap GAE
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

            # Sparse decaying async teacher poll/submit (ZERO blocking!)
            elapsed_min = (time.time() - t_start) / 60.0
            bh = ((upd + 1) * B * T) / 36000.0
            teacher_rec = None
            if teacher is not None and graph is not None:
                teacher_rec = teacher.poll(graph)
                if teacher_rec:
                    print(f"[teacher] {json.dumps(teacher_rec)}", flush=True)
                if teacher.should_call(elapsed_min, graph.n):
                    teacher.submit(graph, elapsed_min, bh)

            # --- Two-Timescale Update: Online PPO + Online Prox/CRL + Off-Policy Prioritized Goal-Free Distillation + KL Anchor ---
            brain.train()
            ent_s_l, ent_b_l, vf_l, inv_c, dist_l = [], [], [], [], []
            zG_r = torch.zeros(args.minibatch, T, 64, 128, dtype=torch.float16, device=dev)
            zhg_r = torch.zeros(args.minibatch, T, dtype=torch.float32, device=dev)
            for _ in range(args.epochs):
                perm = torch.randperm(B, device=dev)
                for i0 in range(0, B, args.minibatch):
                    idx = perm[i0:i0 + args.minibatch]
                    m = len(idx)
                    with torch.autocast("cuda", torch.bfloat16):
                        h, vis, hl, mu, ls, bl, val = brain.forward_seq(
                            b_S[idx], b_M[idx], b_V[idx], b_Gs[idx], b_Gv[idx], b_hg[idx],
                            b_ppad[idx], b_sense[idx], b_seg[idx],
                        )
                        new_lp, ent_s, ent_b = brain.eval_pad(hl, mu, ls, bl, b_u[idx], b_keep[idx], b_pad[idx], prev_stick=b_ppad[idx, :, 0], allowed=allowed_t)
                        ratio = (new_lp - b_logp[idx]).exp()
                        a_mb = adv_n[idx]
                        l_pg = -torch.minimum(ratio * a_mb, ratio.clamp(1 - args.clip, 1 + args.clip) * a_mb).mean()
                        l_vf = 0.5 * F.smooth_l1_loss(val, ret[idx])
                        l_ent = -(args.ent_coef * ent_s.mean() + args.btn_ent_coef * ent_b.mean())
                        l_inv, l_fwd, icos = brain.aux_losses(h, vis, b_pad[idx], b_M[idx], b_dstep[idx], b_seg[idx])
                        l_prox, _ = brain.prox_loss(b_S[idx], b_V[idx], b_seg[idx], b_dstep[idx])
                        l_crl, _ = brain.crl_loss(h, b_S[idx], b_pad[idx], b_seg[idx], b_dstep[idx], n_anchors=64)
                        loss = (l_pg + args.vf_coef * l_vf + l_ent
                                + args.aux_coef * (l_inv + l_fwd)
                                + args.prox_coef * l_prox
                                + args.crl_coef * l_crl)

                        # Prioritized Frontier Replay -> Goal-Free Distillation (bounded directional+button loss, zero logstd collapse!)
                        l_dist = mu.new_zeros(())
                        if len(replay) >= 2 and args.distill_coef > 0:
                            rb = replay.sample(min(args.minibatch, len(replay)), dev)
                            mr = rb["S"].shape[0]
                            sn_gf = rb["sense"].clone()
                            sn_gf[..., 2:6] = 0.0  # strictly goal-free inputs!
                            _, _, hl_r, mu_r, ls_r, bl_r, _ = brain.forward_seq(
                                rb["S"], rb["M"], rb["V"], zG_r[:mr], zG_r[:mr], zhg_r[:mr],
                                rb["ppad"], sn_gf, rb["seg"],
                            )
                            xy_tgt = cell_to_xy(rb["pad"][..., 0], brain.stick_xy_tab)
                            l_xy = F.smooth_l1_loss(torch.tanh(mu_r), xy_tgt, reduction="none").sum(-1)
                            btn_tgt = (rb["pad"][..., 1:1 + brain.nb] > 0).float()
                            l_bt = (F.binary_cross_entropy_with_logits(bl_r, btn_tgt, reduction="none") * allowed_t.float()).sum(-1)
                            l_hd = F.binary_cross_entropy_with_logits(hl_r, rb["keep"].float(), reduction="none")
                            mv = (rb["dstep"] > 0.012).float()
                            w_r = (rb["priority"][:, None] / rb["priority"].mean().clamp(min=1.0)) * mv
                            l_dist = ((l_xy + 0.5 * l_bt + 0.25 * l_hd) * w_r).sum() / w_r.sum().clamp(min=1.0)
                            loss = loss + args.distill_coef * l_dist

                        # Optional gentle directional anchor on stick mu ONLY (never handcuffs button head or logstd!)
                        if anchor is not None and args.kl_anchor > 0:
                            with torch.no_grad():
                                _, _, _, mu_a, _, _, _ = anchor.forward_seq(
                                    b_S[idx], b_M[idx], b_V[idx], b_Gs[idx], b_Gv[idx], b_hg[idx],
                                    b_ppad[idx], b_sense[idx], b_seg[idx],
                                )
                            loss = loss + args.kl_anchor * F.smooth_l1_loss(torch.tanh(mu), torch.tanh(mu_a))

                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(brain.parameters(), 1.0)
                    opt.step()
                    ent_s_l.append(float(ent_s.detach().mean())); ent_b_l.append(float(ent_b.detach().mean()))
                    vf_l.append(float(l_vf.detach())); inv_c.append(float(icos.detach())); dist_l.append(float(l_dist.detach()))

            upd += 1
            bh = (upd * B * T) / 36000.0
            fps = (B * T) / max(time.perf_counter() - t_u0, 1e-6)
            row = {
                "upd": upd, "bh": round(bh, 3), "min": round((time.time() - t_start) / 60, 2), "fps": round(fps, 1),
                "rew": round(u_rew / (B * T), 4), "r_nov": round(u_nov / (B * T), 4), "r_ev": round(u_ev / (B * T), 4),
                "deaths": u_deaths, "cells": round(float(np.mean([len(c) for c in u_cells])), 2),
                "g_nodes": graph.n if graph else 0, "g_arr": u_wp_arr, "rep": len(replay),
                "llm_calls": teacher.calls_made if teacher else 0,
                "ent_s": round(float(np.mean(ent_s_l)), 3), "inv_cos": round(float(np.mean(inv_c)), 3),
                "dist_l": round(float(np.mean(dist_l)), 3),
            }
            if args.game == "doom":
                row.update(u_frags=u_frags, u_hits=u_hits, u_dmg=u_dmg, tot_frags=tot_frags, tot_hits=tot_hits, tot_dmg=tot_dmg)
            else:
                row.update(castle=tot_castle, paint_t=tot_paint, bob=tot_bob, stars=tot_stars,
                           min_z=round(u_min_z, 1) if u_min_z < 1e8 else None,
                           max_y=round(u_max_y, 1) if u_max_y > -1e8 else None)
            line = json.dumps(row)
            print(line, flush=True)
            with open(out / "log.jsonl", "a") as fh:
                fh.write(line + "\n")

            if upd % args.save_every == 0:
                ck_out = {"brain": brain.state_dict(), "brain_cfg": brain.cfg, "eye": eye.state_dict(),
                          "update": upd, "bh": bh, "game": args.game, "resume": args.resume,
                          "llm_calls": teacher.calls_made if teacher else 0}
                torch.save(ck_out, out / "latest.pt")
                torch.save(ck_out, out / f"ckpt_u{upd:04d}.pt")
    finally:
        if teacher is not None:
            teacher.close()
        env.close()

    ck_out = {"brain": brain.state_dict(), "brain_cfg": brain.cfg, "eye": eye.state_dict(),
              "update": upd, "bh": (upd * B * T) / 36000.0, "game": args.game, "resume": args.resume,
              "llm_calls": teacher.calls_made if teacher else 0}
    torch.save(ck_out, out / "latest.pt")
    torch.save(ck_out, out / "final.pt")
    print(f"[done] saved {out / 'final.pt'}", flush=True)


if __name__ == "__main__":
    main()
