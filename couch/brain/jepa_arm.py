import math

import numpy as np
import torch

from couch.adapter.base import STICK
from couch.brain.embodied import cell_to_xy
from couch.brain.geosem_brain import SpatialEpisodicMemory
from couch.brain.geosem_eye import AFF_IDX, TriStreamEye
from couch.brain.jepa_world import JepaWorld

STILL = STICK["center"]
OUTER8 = (2, 4, 14, 24, 22, 20, 10, 0)  # clockwise starting at UP (0 deg, 45, 90, ..., 315)
OBJ_KINDS = ("passage", "path", "landmark", "item", "entity")
OBJ_AFF_IDS = tuple(AFF_IDX[k] for k in OBJ_KINDS)
OBJ_PRI = (2.5, 1.7, 1.4, 2.0, 1.5)
OBJ_THRESH = (0.30, 0.30, 0.34, 0.28, 0.30)


class CausalPlaceMemory:
    def __init__(self, n_envs, cap=192, d_place=64, device="cuda"):
        self.n, self.cap, self.d, self.dev = int(n_envs), int(cap), int(d_place), torch.device(device)
        self.keys = torch.zeros(self.n, self.cap, 49, self.d, dtype=torch.float16, device=self.dev)
        self.count = torch.zeros(self.n, dtype=torch.long, device=self.dev)
        self.ptr = torch.zeros(self.n, dtype=torch.long, device=self.dev)
        self.pen = torch.zeros(self.n, self.cap, 8, dtype=torch.float32, device=self.dev)

    def reset(self, mask=None):
        if mask is None:
            self.count.zero_(); self.ptr.zero_(); self.pen.zero_()
        else:
            m = torch.as_tensor(mask, device=self.dev).bool()
            self.count[m] = 0; self.ptr[m] = 0; self.pen[m] = 0.0

    @torch.no_grad()
    def _match(self, vp):
        has = self.count > 0
        sim = torch.einsum("bkd,bmkd->bm", vp.half(), self.keys).float().div_(49.0)
        valid = torch.arange(self.cap, device=self.dev)[None] < self.count[:, None]
        best_sim, best_idx = sim.masked_fill(~valid, -1.0).max(dim=1)
        return torch.where(has, best_idx, torch.full_like(best_idx, -1)), torch.where(has, best_sim, torch.zeros_like(best_sim))

    @torch.no_grad()
    def query_penalties(self, vp, cand_xy):
        B, K = vp.shape[0], cand_xy.shape[1]
        best_idx, best_sim = self._match(vp)
        ang = torch.atan2(cand_xy[..., 1], cand_xy[..., 0])
        sec = ((ang + math.pi) / (math.pi / 4.0)).long().clamp(0, 7)
        is_mov = cand_xy.norm(dim=-1) > 0.15
        out = torch.zeros(B, K, device=self.dev)
        ok = (best_idx >= 0) & (best_sim >= 0.72)
        if bool(ok.any()):
            bi = ok.nonzero().squeeze(1)
            p8 = self.pen[bi, best_idx[bi]]
            out[bi] = p8.gather(1, sec[bi]) * is_mov[bi].float()
        return out

    @torch.no_grad()
    def record_failure(self, vp, stick_xy, amount):
        m = (amount > 0.05) & (stick_xy.norm(dim=-1) > 0.15)
        if not bool(m.any()):
            return
        best_idx, best_sim = self._match(vp)
        ang = torch.atan2(stick_xy[:, 1], stick_xy[:, 0])
        sec = ((ang + math.pi) / (math.pi / 4.0)).long().clamp(0, 7)
        for b in m.nonzero().squeeze(1).tolist():
            s = int(sec[b])
            if int(best_idx[b]) >= 0 and float(best_sim[b]) >= 0.76:
                nid = int(best_idx[b])
            else:
                nid = int(self.ptr[b])
                self.keys[b, nid] = vp[b].half()
                self.pen[b, nid].zero_()
                self.ptr[b] = (nid + 1) % self.cap
                self.count[b] = min(int(self.count[b]) + 1, self.cap)
            a = float(amount[b])
            self.pen[b, nid, s] = min(float(self.pen[b, nid, s]) + a, 4.5)
            self.pen[b, nid, (s - 1) % 8] = min(float(self.pen[b, nid, (s - 1) % 8]) + 0.45 * a, 3.0)
            self.pen[b, nid, (s + 1) % 8] = min(float(self.pen[b, nid, (s + 1) % 8]) + 0.45 * a, 3.0)


class ObjectPermanenceMemory:
    """Pure-Pixel Egocentric 3D Object Permanence & Local Spatial Occupancy Map (H1/H6-strict, 0 telemetry).

    Projects universal 3D affordances (passage, path, landmark, item, entity) from Depth-Anything-V2 + SigLIP2
    into body-camera 3D coordinates (x_fwd, y_right, z_up), and updates EVERY stored object across camera turns
    and body movement via learned Visual Odometry (d_fwd, d_right, d_z, d_yaw) so landmarks/doors/bridges/enemies
    persist in memory even when temporarily rotated behind the camera or occluded.
    """

    def __init__(self, n_envs, n_slots=16, device="cuda"):
        self.n = int(n_envs)
        self.M = int(n_slots)
        self.dev = torch.device(device)
        self.pos = torch.zeros(self.n, self.M, 3, device=self.dev)       # [x_fwd, y_right, z_up] meters
        self.kind = torch.zeros(self.n, self.M, dtype=torch.long, device=self.dev)
        self.conf = torch.zeros(self.n, self.M, device=self.dev)
        self.visited = torch.zeros(self.n, self.M, device=self.dev)
        self.active = torch.zeros(self.n, self.M, dtype=torch.bool, device=self.dev)
        self.goal_slot = torch.full((self.n,), -1, dtype=torch.long, device=self.dev)
        self.goal_age = torch.zeros(self.n, dtype=torch.long, device=self.dev)
        self.goal_best_d = torch.full((self.n,), 999.0, device=self.dev)
        self.goal_stale = torch.zeros(self.n, dtype=torch.long, device=self.dev)
        self.pri_t = torch.tensor(OBJ_PRI, device=self.dev)

        # Precompute 14x14 horizontal/vertical camera ray factors (FOV ~62 deg -> tan(31)=0.60)
        lin = torch.linspace(-1.0, 1.0, 14, device=self.dev)
        yy, xx = torch.meshgrid(lin, lin, indexing="ij")
        self.ray_u = xx * 0.60       # right offset per unit forward depth
        self.ray_v = (-yy) * 0.45    # up offset per unit forward depth

    def reset(self, mask=None):
        if mask is None:
            self.pos.zero_(); self.conf.zero_(); self.visited.zero_(); self.active.zero_()
            self.goal_slot.fill_(-1); self.goal_age.zero_(); self.goal_best_d.fill_(999.0); self.goal_stale.zero_()
        else:
            m = torch.as_tensor(mask, device=self.dev).bool()
            self.pos[m] = 0.0; self.conf[m] = 0.0; self.visited[m] = 0.0; self.active[m] = False
            self.goal_slot[m] = -1; self.goal_age[m] = 0; self.goal_best_d[m] = 999.0; self.goal_stale[m] = 0

    @torch.no_grad()
    def propagate_odometry(self, vo_step):
        """Transform all permanent 3D object slots by realized visual odometry [d_fwd, d_right, d_z, d_yaw]."""
        df = vo_step[:, 0:1].clamp(-1.5, 1.5)
        dr = vo_step[:, 1:2].clamp(-1.5, 1.5)
        dz = vo_step[:, 2:3].clamp(-1.5, 1.5)
        dy = vo_step[:, 3:4].clamp(-0.7, 0.7)
        c, s = (-dy).cos(), (-dy).sin()
        x0 = self.pos[..., 0] - df
        y0 = self.pos[..., 1] - dr
        self.pos[..., 0] = x0 * c - y0 * s
        self.pos[..., 1] = x0 * s + y0 * c
        self.pos[..., 2] = self.pos[..., 2] - dz
        # Slow confidence decay (~25 seconds half-life) so objects survive long turns & detours!
        self.conf.mul_(0.996)
        self.active &= (self.conf > 0.08) & (self.pos[..., :2].norm(dim=-1) < 35.0)
        # Mark reached objects as visited (passages have tighter arrival threshold so body enters doorway!)
        d_xy = torch.hypot(self.pos[..., 0], self.pos[..., 1])
        is_pass = self.kind == 0
        arr_r = torch.where(is_pass, 1.2, 2.0)
        reached = self.active & (d_xy < arr_r)
        self.visited = torch.where(reached, (self.visited + 0.35).clamp(max=1.5), self.visited)

    @torch.no_grad()
    def observe_frame(self, geo, aff):
        """Extract visible 3D object peaks from (Depth-Anything-V2, SigLIP2) and fuse into permanent slots."""
        # Approximate metric range from normalized inverse depth (1.0 -> 1.6m near, 0.0 -> 20m far)
        d_norm = geo[..., 0].clamp(0.0, 1.0)
        dist_map = 1.6 / (0.08 + 0.92 * d_norm)  # (B, 14, 14)
        not_av = (aff[..., AFF_IDX["avatar"]] < 0.45).float()
        not_haz = (aff[..., AFF_IDX["hazard"]] < 0.45).float()
        mask_ok = not_av * not_haz

        for k_idx, (aff_id, thr) in enumerate(zip(OBJ_AFF_IDS, OBJ_THRESH)):
            score_map = aff[..., aff_id] * mask_ok  # (B, 14, 14)
            flat = score_map.reshape(self.n, 196)
            pk_val, pk_idx = flat.max(dim=-1)  # (B,)
            hit = pk_val >= thr
            if not bool(hit.any()):
                continue
            r = pk_idx // 14
            c = pk_idx % 14
            ar = torch.arange(self.n, device=self.dev)
            dist = dist_map[ar, r, c]
            x_f = dist
            y_r = dist * self.ray_u[r, c]
            z_u = dist * self.ray_v[r, c]
            obs_p = torch.stack([x_f, y_r, z_u], dim=-1)  # (B, 3)

            for b in hit.nonzero().squeeze(1).tolist():
                op = obs_p[b]
                same_k = self.active[b] & (self.kind[b] == k_idx)
                merged = False
                if bool(same_k.any()):
                    d_slots = (self.pos[b, :, :2] - op[:2]).norm(dim=-1).masked_fill(~same_k, 1e6)
                    best_d, best_s = d_slots.min(dim=0)
                    merge_r = max(2.8, 0.38 * float(dist[b]))
                    if float(best_d) < merge_r:
                        si = int(best_s)
                        self.pos[b, si] = 0.65 * self.pos[b, si] + 0.35 * op
                        self.conf[b, si] = min(1.0, float(self.conf[b, si]) + 0.30 * float(pk_val[b]))
                        merged = True
                if not merged:
                    # Pick an inactive slot or overwrite lowest-utility (visited/faded) slot (never overwrite active committed goal!)
                    if bool((~self.active[b]).any()):
                        si = int((~self.active[b]).nonzero()[0].item())
                    else:
                        util = self.conf[b] * self.pri_t[self.kind[b]] - 1.8 * self.visited[b]
                        gs = int(self.goal_slot[b])
                        if gs >= 0:
                            util[gs] = 1e6
                        si = int(util.argmin().item())
                    self.pos[b, si] = op
                    self.kind[b, si] = k_idx
                    self.conf[b, si] = float(pk_val[b]).__float__()
                    self.visited[b, si] = 0.0
                    self.active[b, si] = True

    @torch.no_grad()
    def get_committed_goal(self, haz_ahead=None):
        """Select or maintain persistent macro subgoal (B, 3) + valid mask (B,) with hysteresis & falsification."""
        d_xy = torch.hypot(self.pos[..., 0], self.pos[..., 1]).clamp(min=0.5)
        # Prefer high-priority unvisited confident objects that are within reachable distance (not 30m away noise)
        util = self.conf * self.pri_t[self.kind] / (1.0 + 0.05 * d_xy) - 2.2 * self.visited
        # Universal routing prior: when a hazard (water/lava/chasm) blocks straight ahead, prioritize a path/bridge!
        if haz_ahead is not None:
            need_path = (haz_ahead > 0.22)[:, None] & (self.kind == 1) & (self.visited < 0.8)
            util = torch.where(need_path, util + 1.6, util)
        util = util.masked_fill(~self.active, -1e6)

        goal_pos = torch.zeros(self.n, 3, device=self.dev)
        goal_kind = torch.full((self.n,), -1, dtype=torch.long, device=self.dev)
        has_goal = torch.zeros(self.n, dtype=torch.bool, device=self.dev)

        for b in range(self.n):
            gs = int(self.goal_slot[b])
            if gs >= 0:
                if (not bool(self.active[b, gs])) or float(self.visited[b, gs]) >= 0.95 or int(self.goal_age[b]) > 180:
                    gs = -1
                else:
                    cur_d = float(d_xy[b, gs])
                    if cur_d < float(self.goal_best_d[b]) - 0.35:
                        self.goal_best_d[b] = cur_d
                        self.goal_stale[b] = 0
                    else:
                        self.goal_stale[b] += 1
                    if int(self.goal_stale[b]) > 36:  # 3.6s without getting closer -> falsify & try next object!
                        self.visited[b, gs] = min(1.5, float(self.visited[b, gs]) + 0.65)
                        gs = -1

            if gs >= 0:
                # Hysteresis bonus keeps commitment stable across camera turns!
                util[b, gs] += 1.25
            best_u, best_s = util[b].max(dim=0)
            if float(best_u) > 0.15:
                ns = int(best_s)
                if ns != gs:
                    self.goal_slot[b] = ns
                    self.goal_age[b] = 0
                    self.goal_best_d[b] = float(d_xy[b, ns])
                    self.goal_stale[b] = 0
                else:
                    self.goal_age[b] += 1
                goal_pos[b] = self.pos[b, ns]
                goal_kind[b] = self.kind[b, ns]
                has_goal[b] = True
            else:
                self.goal_slot[b] = -1
        return goal_pos, goal_kind, has_goal


def build_multistep_plans(allowed_mask, nb, S=4, device="cuda"):
    """Build K=48 coherent multi-step (S=4 x 0.4s = 1.6s) action sequences with ZERO idle-jump reward-hacking!"""
    seqs = []
    allow_idx = [i for i in range(nb) if bool(allowed_mask[i])]
    b_jump = allow_idx[0] if len(allow_idx) > 0 else -1

    def _pad(cell, btn=-1):
        r = [cell] + [0] * nb
        if btn >= 0:
            r[1 + btn] = 1
        return r

    # 1. 8 straight sustained running plans (all 8 compass directions)
    for sc in OUTER8:
        seqs.append([_pad(sc)] * S)

    # 2. 16 smooth curved detour plans (start direction -> curve +/-45 deg on steps 1..S-1 to go around obstacles/bridges!)
    for i, sc in enumerate(OUTER8):
        sc_r = OUTER8[(i + 1) % 8]
        sc_l = OUTER8[(i - 1) % 8]
        seqs.append([_pad(sc)] + [_pad(sc_r)] * (S - 1))
        seqs.append([_pad(sc)] + [_pad(sc_l)] * (S - 1))

    # 3. 8 sharp 90-deg turn / escape plans (turn out of corners/alcoves -> move cleanly!)
    for i, sc in enumerate(OUTER8):
        sc_90 = OUTER8[(i + 2) % 8]
        seqs.append([_pad(sc)] + [_pad(sc_90)] * (S - 1))

    # 4. 8 ballistic running-jump / action-0 plans (press primary button on step 0, sustain direction!)
    if b_jump >= 0:
        for sc in OUTER8:
            seqs.append([_pad(sc, b_jump)] + [_pad(sc)] * (S - 1))

    # 5. Button-augmented forward / strafe / attack plans (up to 8 slots covering all allowed buttons)
    for bi in allow_idx:
        seqs.append([_pad(2, bi), _pad(2, bi), _pad(2), _pad(2)])
        if len(seqs) >= 48:
            break
    # Pad to clean fixed size if fewer buttons allowed (add reverse-then-turn escape sequences)
    i = 0
    while len(seqs) < 48:
        sc = OUTER8[i % 8]
        sc_opp = OUTER8[(i + 4) % 8]
        seqs.append([_pad(sc_opp), _pad(sc), _pad(sc), _pad(sc)])
        i += 1
    return torch.tensor(seqs[:48], dtype=torch.long, device=device)  # (48, S, 1+nb)


class JepaHierarchicalArm:
    """Universal Hierarchical Multi-Step Latent JEPA + Object Permanence + 2611.24778v1 Counterfactual Brain.

    H1-H7 strict (pixels in, pad out, ~10 ms at B=1 = ~100 Hz, 0 LLM at test time, identical code for every game):
    1. TriStreamEye (Depth-Anything-V2 + SigLIP 2 + V-JEPA 2) -> universal 3D geometry/affordances/motion.
    2. JepaWorld visual odometry -> ObjectPermanenceMemory maintains 3D locations of doors/bridges/landmarks/items/enemies
       even across camera turns and occlusions, committing to a persistent macro subgoal.
    3. Multi-step (1.6s) autoregressive latent rollout over 48 structured trajectories with 2611.24778v1 online
       residual observer (cancels persistent physics offsets zero-shot) + 1-shot hindsight counterfactual retry +
       CausalPlaceMemory for discontinuous wall contacts.
    """

    def __init__(self, ckpt=None, buttons=(), allowed=None, device="cuda:0", seed=0,
                 plan_every=4, plan_horizon=4, calibrate_ticks=16, deterministic=False):
        self.dev = torch.device(device or "cuda:0")
        self.nb = len(buttons)
        self.allowed = np.ones(9, dtype=bool)
        if allowed is not None:
            self.allowed[:] = False
            self.allowed[:len(allowed)] = np.asarray(allowed, dtype=bool)
        self.seed = int(seed)
        self.plan_every = int(plan_every)
        self.S = int(plan_horizon)
        self.cal_ticks = int(calibrate_ticks)
        self.det = bool(deterministic)

        self.ckpt_data = torch.load(ckpt, map_location="cpu", weights_only=False) if ckpt else None
        cfg = self.ckpt_data["jw_cfg"] if self.ckpt_data else {}
        self.jw = JepaWorld(**cfg).to(self.dev).eval()
        if self.ckpt_data:
            self.jw.load_state_dict(self.ckpt_data["jw"])
        self.plans = build_multistep_plans(self.allowed, self.jw.nb, S=self.S, device=self.dev)  # (48, S, 10)
        self.plan_xy0 = cell_to_xy(self.plans[:, 0, 0], self.jw.stick_xy_tab)                    # (48, 2)
        self.plan_btn0 = (self.plans[:, 0, 1:] > 0).any(dim=-1).float()                          # (48,)
        self.allow_idx = [i for i in range(self.jw.nb) if bool(self.allowed[i])]
        self.eye = None
        self.n = 0

    def reset(self, n):
        self.n = int(n)
        torch.manual_seed(self.seed)
        if self.eye is None or self.eye.n != self.n:
            eye_sd = self.ckpt_data.get("eye") if self.ckpt_data else None
            seed = int(eye_sd["seed"]) if eye_sd else 0
            self.eye = TriStreamEye(self.dev, n_streams=self.n, seed=seed, graph=(self.n == 1))
            if eye_sd:
                self.eye.load_state_dict(eye_sd)
        else:
            self.eye.reset()
        self.st = self.jw.new_stream(self.n, device=self.dev, dtype=torch.bfloat16)
        self.mem = SpatialEpisodicMemory(self.n, cap=256, d_place=self.eye.d_place, device=self.dev)
        self.causal = CausalPlaceMemory(self.n, cap=192, d_place=self.eye.d_place, device=self.dev)
        self.obj_mem = ObjectPermanenceMemory(self.n, n_slots=16, device=self.dev)

        self.prev_pad = torch.zeros(self.n, 1 + self.jw.nb, dtype=torch.long, device=self.dev)
        self.prev_pad[:, 0] = STILL
        self.cur_pad = self.prev_pad.clone()
        self.hold_left = torch.zeros(self.n, dtype=torch.long, device=self.dev)
        self.life_t = torch.zeros(self.n, dtype=torch.long, device=self.dev)
        self.stuck_t = torch.zeros(self.n, dtype=torch.long, device=self.dev)
        self.prev_rgb = torch.zeros(self.n, 3, dtype=torch.float32, device=self.dev)
        self.was_dark = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        self.z_prev = torch.zeros(self.n, self.jw.d, dtype=torch.float32, device=self.dev)
        self.has_z_prev = torch.zeros(self.n, dtype=torch.bool, device=self.dev)

        # 2611.24778v1 Online Residual Observer & Hindsight Counterfactual state!
        self.macro_z0 = torch.zeros(self.n, self.jw.d, dtype=torch.float32, device=self.dev)
        self.macro_c0 = torch.zeros(self.n, self.jw.d, dtype=torch.float32, device=self.dev)
        self.macro_a0 = self.prev_pad.clone()
        self.macro_age = torch.zeros(self.n, dtype=torch.long, device=self.dev)
        self.res_ema = torch.zeros(self.n, 4, dtype=torch.float32, device=self.dev)
        self.cf_pref_xy = torch.zeros(self.n, 2, dtype=torch.float32, device=self.dev)
        self.cf_pref_ttl = torch.zeros(self.n, dtype=torch.long, device=self.dev)
        self.warmed = False

        # Short 16-tick active embodiment self-calibration (4 cardinal moves x 4 ticks -> fills c_t cleanly!)
        cal = [2, 2, 2, 2, 14, 14, 14, 14, 22, 22, 22, 22, 10, 10, 10, 10]
        self.cal_t = torch.tensor([[sc] + [0] * self.jw.nb for sc in cal], dtype=torch.long, device=self.dev)

    @torch.no_grad()
    def warm(self, frames):
        self.eye.step(frames, new=None)
        f = torch.as_tensor(np.asarray(frames), device=self.dev, dtype=torch.float32)
        if f.ndim == 3:
            f = f.unsqueeze(0)
        self.prev_rgb.copy_(f.mean(dim=(1, 2)) / 255.0)
        self.was_dark.copy_(self.prev_rgb.mean(dim=-1) < 0.08)
        self.warmed = True

    @torch.no_grad()
    def observe(self, sent_pad):
        p = torch.as_tensor(sent_pad, device=self.dev, dtype=torch.long)
        prev = torch.zeros_like(self.prev_pad)
        prev[:, :p.shape[-1]] = p
        changed = (prev != self.cur_pad).any(dim=-1)
        self.prev_pad.copy_(prev)
        if bool(changed.any()):
            self.cur_pad = torch.where(changed[:, None], prev, self.cur_pad)
            self.hold_left = torch.where(changed, torch.zeros_like(self.hold_left), self.hold_left)

    @torch.no_grad()
    def _score_plans(self, egos, gravs, conts, vgs, goal_pos, goal_kind, has_goal, fpen, prev_xy, ui_frz, ctr_ent, haz_lcr=None):
        """Score K=48 imagined 1.6s multi-step trajectories toward the persistent 3D subgoal."""
        B, K, S = egos.shape[:3]
        # Integrate camera-frame 3D egomotion across steps s=0..S-1!
        px = torch.zeros(B, K, device=self.dev)
        py = torch.zeros(B, K, device=self.dev)
        yaw = torch.zeros(B, K, device=self.dev)
        tot_dist = torch.zeros(B, K, device=self.dev)
        tot_blk = torch.zeros(B, K, device=self.dev)
        tot_haz = torch.zeros(B, K, device=self.dev)
        tot_hrt = torch.zeros(B, K, device=self.dev)
        tot_vg = torch.zeros(B, K, device=self.dev)

        for s in range(S):
            df = egos[:, :, s, 0].clamp(-3.5, 3.5)
            dr = egos[:, :, s, 1].clamp(-3.5, 3.5)
            dy = egos[:, :, s, 3].clamp(-1.8, 1.8)
            cy_s, sy_s = yaw.cos(), yaw.sin()
            # Forward moves along (cos(yaw), sin(yaw)); right moves along (-sin(yaw), cos(yaw))
            dx_w = df * cy_s - dr * sy_s
            dy_w = df * sy_s + dr * cy_s
            px = px + dx_w
            py = py + dy_w
            yaw = yaw + dy
            tot_dist = tot_dist + torch.hypot(dx_w, dy_w)
            disc = 0.92 ** s
            tot_blk = tot_blk + disc * torch.sigmoid(conts[:, :, s, 0])
            tot_haz = tot_haz + disc * torch.sigmoid(conts[:, :, s, 1])
            tot_hrt = tot_hrt + disc * torch.sigmoid(conts[:, :, s, 2])
            tot_vg = tot_vg + disc * vgs[:, :, s]

        # 1. Persistent 3D Goal Progress (works even when the goal is currently BEHIND the camera!)
        gx = goal_pos[:, None, 0]  # (B, 1)
        gy = goal_pos[:, None, 1]
        d0 = torch.hypot(gx, gy).clamp(min=0.3)
        d_end = torch.hypot(gx - px, gy - py)
        goal_prog = (d0 - d_end).clamp(-5.0, 6.0)
        # Bearing alignment bonus (crucial in 1st-person when turning toward an off-screen door/enemy/landmark!)
        g_ang = torch.atan2(gy, gx)
        turn_align = torch.cos(yaw - g_ang) - torch.cos(g_ang)
        goal_term = torch.where(has_goal[:, None], 1.6 * goal_prog + 1.1 * turn_align, 0.55 * tot_dist)

        # 2. Physical safety & efficiency (avoid wall contact, hazards, hurt; small button cost so no random bunny-hopping!)
        score = (
            goal_term
            + 0.35 * tot_dist
            - 1.6 * tot_blk
            - 2.8 * tot_haz
            - 2.4 * tot_hrt
            - 0.30 * self.plan_btn0[None]
            + tot_vg
        )

        # 2b. Live directional ground-hazard avoidance (left/center/right water/lava right in front of feet!)
        if haz_lcr is not None:
            p0_x = self.plan_xy0[None, :, 0]  # +1=right, -1=left
            p0_y = self.plan_xy0[None, :, 1]  # +1=forward/up
            w_l = (-p0_x).clamp(min=0.0)
            w_r = p0_x.clamp(min=0.0)
            w_c = p0_y.clamp(min=0.0)
            haz_dir = w_l * (haz_lcr[:, 0:1] - 0.18).clamp(min=0.0) + w_c * (haz_lcr[:, 1:2] - 0.18).clamp(min=0.0) + w_r * (haz_lcr[:, 2:3] - 0.18).clamp(min=0.0)
            score = score - 4.5 * haz_dir

        # 3. Smooth motion continuity & 2611.24778v1 hindsight counterfactual winning direction bonus
        p0_xy = self.plan_xy0[None].expand(B, -1, -1)
        score = score + 0.16 * (p0_xy * prev_xy[:, None]).sum(-1) * (1.0 - torch.sigmoid(conts[:, :, 0, 0]))
        has_cf = self.cf_pref_ttl > 0
        if bool(has_cf.any()):
            cf_align = (p0_xy * self.cf_pref_xy[:, None]).sum(-1)
            score = torch.where(has_cf[:, None], score + 0.90 * cf_align, score)

        # 4. Universal combat/interact boost ONLY when an entity is centered ahead!
        if bool(ctr_ent.any()) and len(self.allow_idx) > 0:
            has_b0 = (self.plans[:, 0, 1 + self.allow_idx[0]] > 0).float()[None]
            score = torch.where(ctr_ent[:, None], score + 1.4 * has_b0, score)

        # 5. Universal UI/dialog dismissal (prefer pressing button when dialog box freezes screen!)
        if bool(ui_frz.any()):
            score = torch.where(ui_frz[:, None], score + 2.5 * self.plan_btn0[None], score)

        return score - fpen

    @torch.no_grad()
    def act(self, frames, first):
        fst = torch.as_tensor(first, device=self.dev, dtype=torch.bool)
        if bool(fst.any()):
            self.mem.reset(fst); self.causal.reset(fst); self.obj_mem.reset(fst)
            self.prev_pad[fst] = 0; self.prev_pad[fst, 0] = STILL
            self.cur_pad[fst] = 0; self.cur_pad[fst, 0] = STILL
            self.hold_left[fst] = 0; self.life_t[fst] = 0; self.stuck_t[fst] = 0
            self.was_dark[fst] = False; self.has_z_prev[fst] = False
            self.macro_age[fst] = 0; self.res_ema[fst] = 0.0; self.cf_pref_ttl[fst] = 0

        f_t = torch.as_tensor(np.asarray(frames), device=self.dev, dtype=torch.float32)
        if f_t.ndim == 3:
            f_t = f_t.unsqueeze(0)
        mean_rgb = f_t.mean(dim=(1, 2)) / 255.0
        is_dark = mean_rgb.mean(dim=-1) < 0.08
        emerged = (~fst) & self.was_dark & (~is_dark)
        rgb_jump = (mean_rgb - self.prev_rgb).abs().max(dim=-1).values
        is_flash = (~fst) & (~is_dark) & (~self.was_dark) & (rgb_jump > 0.22)
        pain_sig = (is_dark | is_flash).float()
        new_life = (fst | emerged).float()
        self.prev_rgb.copy_(mean_rgb); self.was_dark.copy_(is_dark)
        if bool(emerged.any()):
            # Scene transition (e.g., entered castle/doorway/respawn!) -> reset local egocentric object frame cleanly!
            self.obj_mem.reset(emerged); self.res_ema[emerged] = 0.0

        eye_new = None if self.warmed else fst
        self.warmed = False
        geo, aff, _, mot, vp = self.eye.step(frames, new=eye_new)
        haz_bot = aff[:, 8:, :, AFF_IDX["hazard"]]
        haz_foot = aff[:, 8:, 3:11, AFF_IDX["hazard"]].mean(dim=(1, 2))
        haz_lcr = torch.stack([
            haz_bot[:, :, :5].mean(dim=(1, 2)),
            haz_bot[:, :, 4:10].mean(dim=(1, 2)),
            haz_bot[:, :, 9:].mean(dim=(1, 2)),
        ], dim=-1)
        ui_frac = aff[:, :, :, AFF_IDX["ui_dialog"]].mean(dim=(1, 2))
        ctr_ent = (aff[:, 4:11, 5:9, AFF_IDX["entity"]].amax(dim=(1, 2)) > 0.34) & (~is_dark)
        in_haz = (haz_foot > 0.35) & (~is_dark)
        d_step, d_novel, nov_map = self.mem.step(vp, store=(~is_dark) & (~in_haz))

        prev_xy = cell_to_xy(self.prev_pad[:, 0], self.jw.stick_xy_tab)
        stalled_now = (~fst) & (~is_dark) & (d_step < 0.014) & (prev_xy.norm(dim=-1) > 0.2)
        self.stuck_t = torch.where(stalled_now, self.stuck_t + 1, torch.zeros_like(self.stuck_t))
        fail_amt = torch.where(self.stuck_t >= 3, 1.3, 0.0) + torch.where(is_flash, 1.8, 0.0) + torch.where(in_haz, 1.6, 0.0)
        self.causal.record_failure(vp, prev_xy, fail_amt)

        sense = torch.stack([d_step, d_novel, pain_sig, new_life, haz_foot, ui_frac], dim=-1)
        with torch.autocast("cuda", torch.bfloat16):
            c_t, z_t = self.jw.step_context(self.st, geo, aff, mot, nov_map, self.prev_pad, sense, new=fst)
            # 1-tick Pure-Pixel Visual Odometry -> propagate Persistent 3D Object Memory across turns!
            if bool(self.has_z_prev.any()):
                vo1 = self.jw.visual_odometry(self.z_prev.to(z_t.dtype), z_t, macro=False)
                vo1 = torch.where((self.has_z_prev & (~is_dark))[:, None], vo1, torch.zeros_like(vo1))
                self.obj_mem.propagate_odometry(vo1)
        self.z_prev.copy_(z_t.float()); self.has_z_prev.fill_(True)
        if bool((~is_dark).any()):
            self.obj_mem.observe_frame(geo, aff)
        goal_pos, goal_kind, has_goal = self.obj_mem.get_committed_goal(haz_ahead=haz_lcr[:, 1])

        # 2611.24778v1 Online Residual Observer & 1-Shot Hindsight Counterfactual Update every macro_h ticks!
        self.macro_age += 1
        macro_done = (self.macro_age >= self.jw.macro_h) & (self.life_t >= self.cal_ticks) & (~is_dark) & (~fst)
        if bool(macro_done.any()):
            mi = macro_done.nonzero().squeeze(1)
            with torch.autocast("cuda", torch.bfloat16):
                s_obs = self.jw.visual_odometry(self.macro_z0[mi].to(z_t.dtype), z_t[mi], macro=True)
                s_cf, res, _, cont_alt = self.jw.counterfactual_ego(
                    self.macro_z0[mi], self.macro_c0[mi], self.macro_a0[mi], s_obs,
                    self.plans[:8, 0][None].expand(len(mi), -1, -1),
                )
            # Update persistent offset observer ONLY on smooth non-contact transitions (2611.24778v1 Sec 4.3!)
            smooth = (self.stuck_t[mi] == 0) & (~in_haz[mi]) & (~is_flash[mi])
            res_cl = res.clamp(-1.2, 1.2)
            self.res_ema[mi] = torch.where(smooth[:, None], 0.78 * self.res_ema[mi] + 0.22 * res_cl, self.res_ema[mi] * 0.90)

            # 1-Shot Hindsight Credit Assignment: if executed move had large surprise or moved away from goal,
            # find which alternative action a' WOULD have moved closest to the persistent 3D goal under this disturbance!
            surprised = (res[:, :2].norm(dim=-1) > 0.45) & has_goal[mi] & smooth
            if bool(surprised.any()):
                si_loc = surprised.nonzero().squeeze(1)
                gi = mi[si_loc]
                gx_s = goal_pos[gi, None, 0]; gy_s = goal_pos[gi, None, 1]
                cf_d = torch.hypot(gx_s - s_cf[si_loc, :, 0], gy_s - s_cf[si_loc, :, 1])
                best_cf = cf_d.argmin(dim=-1)  # index in 0..7 (OUTER8)
                self.cf_pref_xy[gi] = self.plan_xy0[best_cf]
                self.cf_pref_ttl[gi] = 8

        self.cf_pref_ttl = (self.cf_pref_ttl - 1).clamp(min=0)
        ui_frz = ((ui_frac > 0.14) & (self.stuck_t >= 3)) | ((self.stuck_t >= 6) & (d_step < 0.004))
        replan = (self.hold_left <= 0) | (self.stuck_t >= 2) | ui_frz | is_flash | emerged | fst
        in_cal = (self.life_t < min(self.cal_ticks, len(self.cal_t))) & (~is_dark)

        if bool((replan & (~in_cal)).any()):
            K = self.plans.shape[0]
            with torch.autocast("cuda", torch.bfloat16):
                egos, gravs, conts, vgs = self.jw.rollout_plans(
                    z_t, c_t, self.plans[None].expand(self.n, -1, -1, -1), ego_offset=self.res_ema,
                )
            fpen = self.causal.query_penalties(vp, self.plan_xy0[None].expand(self.n, -1, -1))
            scores = self._score_plans(egos, gravs, conts, vgs, goal_pos, goal_kind, has_goal, fpen, prev_xy, ui_frz, ctr_ent, haz_lcr=haz_lcr)
            if self.det:
                best_k = scores.argmax(dim=-1)
            else:
                # Sharp temperature over top plans (keeps deterministic goal focus without twitchy loops!)
                best_k = torch.multinomial(torch.softmax(scores * 6.0, dim=-1), 1).squeeze(-1)
            new_pad = self.plans[best_k, 0].clone()
            # Universal rising-edge button tap on frozen UI/dialog screens: release on alternating ticks so text advances!
            if bool(ui_frz.any()) and len(self.allow_idx) > 0:
                prev_any_b = (self.prev_pad[:, 1:] > 0).any(dim=-1)
                tap_pad = torch.zeros_like(new_pad); tap_pad[:, 0] = STILL
                b_ui = self.allow_idx[0]
                tap_pad[~prev_any_b, 1 + b_ui] = 1  # press if released last tick; release if held last tick!
                new_pad = torch.where(ui_frz[:, None], tap_pad, new_pad)
            upd_m = replan & (~in_cal)
            self.cur_pad = torch.where(upd_m[:, None], new_pad, self.cur_pad)
            next_hold = torch.where(ui_frz, torch.ones_like(self.hold_left), torch.full_like(self.hold_left, self.plan_every))
            self.hold_left = torch.where(upd_m, next_hold, self.hold_left)
            # Snapshot start of new macro-step for 2611.24778v1 residual measurement!
            self.macro_z0 = torch.where(upd_m[:, None], z_t.float(), self.macro_z0)
            self.macro_c0 = torch.where(upd_m[:, None], c_t.float(), self.macro_c0)
            self.macro_a0 = torch.where(upd_m[:, None], new_pad, self.macro_a0)
            self.macro_age = torch.where(upd_m, torch.zeros_like(self.macro_age), self.macro_age)

        if bool(in_cal.any()):
            ci = self.life_t.clamp(max=len(self.cal_t) - 1)
            self.cur_pad = torch.where(in_cal[:, None], self.cal_t[ci], self.cur_pad)
            self.hold_left = torch.where(in_cal, torch.zeros_like(self.hold_left), self.hold_left)

        self.hold_left = (self.hold_left - 1).clamp(min=0)
        self.life_t += 1
        self.prev_pad.copy_(self.cur_pad)
        return self.cur_pad[:, :1 + self.nb].cpu().numpy().astype(np.uint8)
