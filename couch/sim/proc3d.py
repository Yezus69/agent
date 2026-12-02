import math

import torch

from couch.adapter.base import CELLS, STICK, stick_dir
from couch.sim.proc3d_world import (BODY_H, BODY_R, BRIDGE, BRIDGEM, CEIL, CRATE, DT, FUNCS, GATE, GROUND, HAZARD, N_BALL, N_BOX,
                                    N_COL, N_ENT, N_WED, NAMES, PITM, PLAT, PLATM, RAMP, SWITCH, SWITCHM, WALL, Draws, _h32,
                                    default_params, generate)

INF, FADE = 1e4, 5
JUMP, INTERACT, CAM_L, CAM_R, STRAFE_L, STRAFE_R, DASH, PAUSE = range(len(FUNCS))
PATROL, WIND, LUNGE, RECOVER, DISABLED = range(5)
EVENTS = ("hurt", "fall", "death", "respawn", "pickup", "switch", "disable", "pause", "grab", "throw", "push", "jump", "portal", "dialog")


def wrap(a):
    return torch.atan2(a.sin(), a.cos())


def sdiv(a, b):
    return a / torch.where(b.abs() < 1e-6, torch.full_like(b, 1e-6), b)


def hsh(a, b):
    x = (a * 12.9898 + b * 78.233).sin() * 43758.5453
    return x - x.floor()


def vnoise(u, v):
    iu, iv = u.floor(), v.floor()
    fu, fv = u - iu, v - iv
    su, sv = fu * fu * (3 - 2 * fu), fv * fv * (3 - 2 * fv)
    a, b, c, d = hsh(iu, iv), hsh(iu + 1, iv), hsh(iu, iv + 1), hsh(iu + 1, iv + 1)
    return a + (b - a) * su + (c - a) * sv + (a - b - c + d) * su * sv


def slab(o, d, lo, hi):
    # segment o + t*d against boxes [lo, hi] (last dim = axes): entry t, exit t, entry axis
    inv = 1 / torch.where(d.abs() < 1e-9, torch.full_like(d, 1e-9), d)
    t0, t1 = (lo - o) * inv, (hi - o) * inv
    tn, ax = torch.minimum(t0, t1).max(-1)
    return tn, torch.maximum(t0, t1).amin(-1), ax


class Proc3DEnv:
    # sampler: None (params uniform over the box, drawn from each world's seed) | tensor (d,) or (B, d) | callable(world indices)
    # returning params (len, d) or (params, seeds). episode_len (int or (lo, hi)) overrides the ep_len parameter when given.
    def __init__(self, n_envs=64, hw=(112, 112), device="cuda", n_buttons=9, episode_len=None, seed=0, chunk=64, sampler=None,
                 canonical_buttons=False, allow_pause=True, v3_features=False, allow_dialog=False, open_gate_frac=0.0):
        assert n_buttons >= len(FUNCS)
        self.n, self.H, self.W, self.nb, self.chunk = int(n_envs), int(hw[0]), int(hw[1]), int(n_buttons), int(chunk)
        self.canonical_buttons, self.allow_pause = bool(canonical_buttons), bool(allow_pause)
        self.v3_features, self.allow_dialog = bool(v3_features), bool(allow_dialog)
        self.open_gate_frac = float(open_gate_frac)
        self.dev = torch.device(device)
        self.ep_range = (episode_len, episode_len) if isinstance(episode_len, int) else episode_len
        self.seed, self.sampler = int(seed), sampler.to(self.dev) if torch.is_tensor(sampler) else sampler
        self.stick = torch.tensor([[ux * r / 2, uy * r / 2] for ux, uy, r in map(stick_dir, range(CELLS))], device=self.dev)
        ys = 1 - (torch.arange(self.H, device=self.dev) + 0.5) / self.H * 2
        xs = ((torch.arange(self.W, device=self.dev) + 0.5) / self.W * 2 - 1) * (self.W / self.H)
        self.px = xs[None, :].expand(self.H, -1).reshape(1, -1, 1)
        self.py = ys[:, None].expand(-1, self.W).reshape(1, -1, 1)
        n, dev = self.n, self.dev

        def z(*s, dt=torch.float32):
            return torch.zeros((n, *s), dtype=dt, device=dev)

        self.pos, self.vel, self.safe_pos = z(3), z(3), z(3)
        self.yaw, self.cam_yaw, self.slope, self.health, self.crate_vy = z(), z(), z(), z(), z()
        self.yaw_rate, self.jump_y0, self.air_top, self.gait = z(), z(), z(), z()
        self.grounded, self.paused, self.sw_on, self.rising = z(dt=torch.bool), z(dt=torch.bool), z(dt=torch.bool), z(dt=torch.bool)
        self.in_water = z(dt=torch.bool)
        self.pit_water = z(2, dt=torch.bool)
        self.portal_on = z(dt=torch.bool)
        self.portal_pos, self.portal_dst = z(3), z(3)
        self.portal_yaw, self.portal_cd = z(), z(dt=torch.long)
        self.dialog_left, self.dialog_at = z(dt=torch.long), z(dt=torch.long)
        self.dialog_top = z(dt=torch.bool)
        self.sup = z(dt=torch.long)
        self.invuln, self.hurt_t, self.fade_t, self.fade_kind, self.stun = (z(dt=torch.long) for _ in range(5))
        self.held, self.collected, self.lives_left = z(dt=torch.long), z(dt=torch.long), z(dt=torch.long)
        self.prev_btn = z(self.nb, dt=torch.bool)
        self.pads = z(4, 1 + self.nb, dt=torch.long)
        self.ball_pos, self.ball_vel = z(N_BALL, 3), z(N_BALL, 3)
        self.col_left = z(N_COL, dt=torch.bool)
        self.ent_pos, self.ent_yaw, self.ent_wp, self.ent_dir = z(N_ENT, 3), z(N_ENT), z(N_ENT, 2), z(N_ENT, 2)
        self.ent_state, self.ent_t = z(N_ENT, dt=torch.long), z(N_ENT, dt=torch.long)
        self.ep_t, self.ep_len, self.slot_ep, self.wkey = z(dt=torch.long), z(dt=torch.long), z(dt=torch.long), z(dt=torch.long)
        self.over = z(dt=torch.bool)
        self.anim = z()
        self.ev = {k: z(dt=torch.bool) for k in EVENTS}
        self.counts = {k: z(dt=torch.long) for k in EVENTS}
        self.prev_counts = {k: z(dt=torch.long) for k in EVENTS}
        self.ego = z(4)
        self.blocked = z(dt=torch.bool)
        self.spec_keys = []

    # ---------------------------------------------------------------- learner API: pixels only
    @torch.no_grad()
    def reset(self, params=None, seeds=None):
        self._new_worlds(torch.arange(self.n, device=self.dev), params, seeds)
        return self._frames(), torch.ones(self.n, dtype=torch.bool, device=self.dev)

    @torch.no_grad()
    def step(self, pad):
        self.pads = torch.cat([torch.as_tensor(pad, device=self.dev).long()[:, None], self.pads[:, :-1]], 1)
        self._tick(self.pads.gather(1, self.latency.view(-1, 1, 1).expand(-1, 1, self.pads.shape[2])).squeeze(1))
        self.ep_t += 1
        first = (self.ep_t >= self.ep_len) | self.over  # a world ends with its lifetime or its last life
        idx = first.nonzero().squeeze(1)
        if len(idx):
            self._new_worlds(idx)
        return self._frames(), first

    # ---------------------------------------------------------------- evaluation only (H1): never feed this to a learner
    def telem(self):
        t = dict(pos=self.pos, vel=self.vel, yaw=self.yaw, cam_yaw=self.cam_yaw, grounded=self.grounded, health=self.health,
                 collected=self.collected, held=self.held, paused=self.paused, dialog=self.dialog_left > 0, in_water=self.in_water,
                 fade=self.fade_t, invuln=self.invuln,
                 sw_on=self.sw_on, gate_top=self.box_hi[:, GATE, 1], gate_on=self.box_on[:, GATE], crate_lo=self.box_lo[:, CRATE],
                 crate_hi=self.box_hi[:, CRATE], ball_pos=self.ball_pos, ball_vel=self.ball_vel, col_left=self.col_left,
                 ent_pos=self.ent_pos, ent_yaw=self.ent_yaw, ent_state=self.ent_state, slope=self.slope, support=self.sup,
                 room=(self.pos[:, 0:1] > self.room_x1[:, :2]).sum(1), ego_fwd_lat_dy_dyaw=self.ego, blocked=self.blocked,
                 safe_pos=self.safe_pos, lives_left=self.lives_left, params=self.params, seed=self.seed_w)
        t = {k: v.clone() for k, v in t.items()}
        t["events"] = {k: v.clone() for k, v in self.ev.items()}
        t["counts"] = {k: v.clone() for k, v in self.counts.items()}
        t["prev_counts"] = {k: v.clone() for k, v in self.prev_counts.items()}
        t["world"] = {k: getattr(self, k).clone() for k in self.spec_keys}
        t["ep_t"], t["ep_len"] = self.ep_t.clone(), self.ep_len.clone()
        return t

    # ---------------------------------------------------------------- world lifecycle
    def _new_worlds(self, idx, params=None, seeds=None):
        ii = idx.to(self.dev)
        if seeds is None:
            seeds = self.seed * 4294967296 + ii * 1048576 + self.slot_ep[ii]
        if params is None:
            sp = self.sampler
            out = default_params(seeds.to(self.dev)) if sp is None else sp(ii) if callable(sp) else (sp if sp.dim() == 1 else sp[ii])
            params, seeds = out if isinstance(out, tuple) else (out, seeds)
        seeds = torch.as_tensor(seeds, device=self.dev).long().expand(len(ii))
        params = torch.as_tensor(params, device=self.dev).float().expand(len(ii), len(NAMES))
        w = generate(params, seeds, self.nb, self.dev)
        if self.canonical_buttons:
            w["btn_fn"] = torch.arange(len(FUNCS), device=self.dev).expand(len(ii), -1).clone()
        if not self.allow_pause:
            w["fn_on"][:, PAUSE] = False
        if self.ep_range is not None:
            lo, hi = self.ep_range
            w["ep_len"] = lo + (Draws(seeds, stream=77)(1)[:, 0] * (hi - lo + 1)).long().clamp(max=hi - lo)
        w["seed_w"] = w.pop("seed")
        for k, v in w.items():
            if not hasattr(self, k):
                setattr(self, k, torch.zeros((self.n, *v.shape[1:]), dtype=v.dtype, device=self.dev))
                self.spec_keys.append(k)
            getattr(self, k)[ii] = v
        self.wkey[ii] = Draws(seeds, stream=99).key
        self.pos[ii] = self.start_pos[ii]
        self.safe_pos[ii] = self.start_pos[ii]
        self.yaw[ii] = self.start_yaw[ii]
        self.cam_yaw[ii] = self.start_yaw[ii]
        self.health[ii] = 1.0
        self.grounded[ii] = True
        self.held[ii] = -1
        self.lives_left[ii] = self.lives[ii]
        self.ball_pos[ii] = self.ball_spawn[ii]
        self.col_left[ii] = self.col_on[ii]
        self.ent_pos[ii] = self.ent_pos0[ii]
        self.ent_yaw[ii] = self.ent_yaw0[ii]
        self.ent_wp[ii] = self.ent_pos0[ii][..., ::2]
        for t in (self.vel, self.slope, self.crate_vy, self.paused, self.sw_on, self.sup, self.invuln, self.hurt_t,
                  self.fade_t, self.fade_kind, self.stun, self.collected, self.prev_btn, self.ball_vel, self.ent_state,
                  self.ent_t, self.ent_dir, self.yaw_rate, self.jump_y0, self.air_top, self.rising, self.pads, self.over, self.ep_t,
                  self.in_water, self.pit_water, self.portal_on, self.portal_pos, self.portal_dst, self.portal_yaw, self.portal_cd,
                  self.dialog_left, self.dialog_at, self.dialog_top, *self.ev.values()):
            t[ii] = 0
        self.pads[ii, :, 0] = STICK["center"]  # the latency queue starts with a neutral pad
        if self.open_gate_frac > 0.0:
            ug = Draws(seeds, stream=0x7301)(1)[:, 0]
            open_g = ug < self.open_gate_frac
            self.box_on[ii, GATE] &= ~open_g
        if self.allow_dialog:
            ud = Draws(seeds, stream=0x7302)(3)
            has_dlg = ud[:, 0] < 0.35
            self.dialog_at[ii] = torch.where(has_dlg, (25 + ud[:, 1] * 140).long(), torch.full_like(ii, 10**9))
            self.dialog_top[ii] = ud[:, 2] < 0.5
        else:
            self.dialog_at[ii] = 10**9
        if self.v3_features:
            self._apply_v3_world(ii, seeds)
        for k in EVENTS:
            self.prev_counts[k][ii] = self.counts[k][ii]
            self.counts[k][ii] = 0
        self.slot_ep[ii] += 1

    def _apply_v3_world(self, ii, seeds):
        # Universal 3D outdoor/water/portal/flanking priors (zero game-specific rules, pure GPU-vectorized geometry)
        u = Draws(seeds, stream=0x7303)(12)
        m = len(ii)
        # 1. Buoyant water basins on ~55% of non-flat pits (replaces instant-death pit with swimmable water!)
        is_w = self.pit_on[ii] & (u[:, :2] < 0.55)
        self.pit_water[ii] = is_w
        self.pit_haz[ii] = self.pit_haz[ii] & ~is_w
        self.pit_d[ii] = torch.where(is_w, 1.8 + 0.8 * u[:, 2:3], self.pit_d[ii])
        # 2. Wide outdoor hilly courtyard + moat + narrow bridge + doorway portal (~45% of v3 worlds)
        out = u[:, 3] < 0.45
        oi = ii[out]
        if len(oi) > 0:
            uo = u[out]
            k = len(oi)
            # Open outdoor courtyard in Room 0..1: widen scale, remove ceiling, open gate, make Room 0+1 a bright outdoor ground
            self.indoor[oi] = False
            self.ceil_h[oi] = 1e3
            self.box_on[oi, GATE] = False
            # Make Room 0 wide and place a water basin + narrow bridge across Room 1 leading to a walkable portal at Door 1!
            # Keep exact arena/wall bounds consistent so collision/rendering stay exact
            rx0_1 = self.room_x0[oi, 1]
            rx1_1 = self.room_x1[oi, 1]
            D = self.depth[oi]
            # Turn band 0 into a full-width water moat with a narrow wooden bridge
            px0 = rx0_1 + 1.2
            px1 = (rx1_1 - 1.5).clamp(min=px0 + 2.2)
            bw = 1.4 + 1.0 * uo[:, 4]
            bz = 1.2 + uo[:, 5] * (D - 2.4 - bw).clamp(min=0.2)
            self.pit_on[oi, 0] = True
            self.pit_water[oi, 0] = True
            self.pit_haz[oi, 0] = False
            self.pit_lo[oi, 0, 0], self.pit_hi[oi, 0, 0] = px0, px1
            self.pit_lo[oi, 0, 1], self.pit_hi[oi, 0, 1] = 0.0, D
            self.pit_d[oi, 0] = 2.0
            self.box_on[oi, BRIDGE] = True
            self.box_mat[oi, BRIDGE] = BRIDGEM
            self.box_lo[oi, BRIDGE] = torch.stack([px0 - 0.4, torch.full_like(px0, -0.3), bz], -1)
            self.box_hi[oi, BRIDGE] = torch.stack([px1 + 0.4, torch.full_like(px0, 0.06), bz + bw], -1)
            # Disable any conflicting wedge/plat in room 1 so bridge is clean
            self.box_on[oi, PLAT] = False
            self.wed_on[oi, 0] = False
            # Add a gentle climbable hill/ramp in Room 0 so 3P outdoor terrain has real elevation
            w0_end = self.room_x1[oi, 0]
            self.wed_on[oi, 1] = True
            self.wed_lo[oi, 1] = torch.stack([w0_end * 0.25, torch.zeros_like(D), D * 0.12], -1)
            self.wed_hi[oi, 1] = torch.stack([w0_end * 0.72, 0.9 + 0.5 * uo[:, 6], D * 0.48], -1)
            # Walkable doorway portal at the far end of Room 1 -> warps into Room 2 interior!
            p_x = rx1_1 - 0.65
            p_z = bz + bw * 0.5
            dst_x = self.room_x0[oi, 2] + 1.2
            dst_z = D * 0.5
            self.portal_on[oi] = True
            self.portal_pos[oi] = torch.stack([p_x, torch.zeros_like(D), p_z], -1)
            self.portal_dst[oi] = torch.stack([dst_x, torch.zeros_like(D), dst_z], -1)
            self.portal_yaw[oi] = math.pi / 2.0  # facing +x deeper into Room 2!
            self.lamp_pos[oi] = torch.stack([p_x, torch.full_like(D, 1.4), p_z], -1)
            self.sw_on[oi] = True
            self.sw_col[oi] = torch.tensor([1.0, 0.85, 0.25], device=self.dev)
            # Outdoor bright grass/earth/sky palette on half of outdoor worlds
            nat = uo[:, 7] < 0.65
            ni = oi[nat]
            if len(ni) > 0:
                self.mat_c1[ni, GROUND] = torch.tensor([0.28, 0.62, 0.24], device=self.dev)
                self.mat_c2[ni, GROUND] = torch.tensor([0.20, 0.48, 0.16], device=self.dev)
                self.mat_c1[ni, WALL] = torch.tensor([0.74, 0.72, 0.68], device=self.dev)
                self.mat_c2[ni, WALL] = torch.tensor([0.56, 0.54, 0.50], device=self.dev)
                self.mat_c1[ni, BRIDGEM] = torch.tensor([0.58, 0.38, 0.20], device=self.dev)
                self.mat_c2[ni, BRIDGEM] = torch.tensor([0.42, 0.26, 0.12], device=self.dev)
                self.sky_top[ni] = torch.tensor([0.22, 0.52, 0.95], device=self.dev)
                self.sky_hor[ni] = torch.tensor([0.62, 0.80, 0.98], device=self.dev)
        # 4. Randomize initial 3P orbit camera yaw (360-deg symmetry -> prevents artificial UP-bias!)
        is_orb = (self.cam_kind[ii] == 2) & (self.ctrl_mode[ii] == 0) & (u[:, 9] < 0.75)
        if bool(is_orb.any()):
            self.cam_yaw[ii] = torch.where(is_orb, wrap(self.start_yaw[ii] + (u[:, 10] * 2.0 - 1.0) * math.pi), self.cam_yaw[ii])
        # 3. Accessible flanking creature in Room 0 (away from start) on ~35% of worlds with entities active
        spawn_r0 = (u[:, 8] < 0.35) & (self.ent_on[ii, 0])
        si = ii[spawn_r0]
        if len(si) > 0:
            w0 = self.room_x1[si, 0]
            D = self.depth[si]
            # Place creature in far half of Room 0 relative to start_pos
            ex = torch.where(self.start_pos[si, 0] < w0 * 0.5, w0 * 0.72, w0 * 0.28)
            ez = torch.where(self.start_pos[si, 2] < D * 0.5, D * 0.72, D * 0.28)
            self.ent_pos[si, 0] = torch.stack([ex, torch.zeros_like(ex), ez], -1)
            self.ent_pos0[si, 0] = self.ent_pos[si, 0]
            self.ent_home_lo[si, 0] = torch.stack([torch.full_like(ex, 1.0), torch.full_like(ex, 1.0)], -1)
            self.ent_home_hi[si, 0] = torch.stack([(w0 - 1.0).clamp(min=1.5), (D - 1.0).clamp(min=1.5)], -1)
            self.ent_wp[si, 0] = torch.stack([ex, ez], -1)

    # ---------------------------------------------------------------- geometry queries (B, N)
    def _wedge_h(self, x, z):
        lo, hi = self.wed_lo[:, None], self.wed_hi[:, None]
        xe, ze = x[..., None], z[..., None]
        tan = (hi[..., 1] - lo[..., 1]) / (hi[..., 0] - lo[..., 0]).clamp(min=1e-3)
        inside = self.wed_on[:, None] & (xe >= lo[..., 0]) & (xe <= hi[..., 0]) & (ze >= lo[..., 2]) & (ze <= hi[..., 2])
        h = lo[..., 1] + tan * (xe - lo[..., 0])  # every wedge rises toward +x
        return h, inside, tan.expand_as(h)

    def _ground(self, x, z, yref, prev_sup=None, skip=-1, step=None):
        # highest support under (x, z) whose top is at most step above yref
        lo, hi = self.box_lo[:, None], self.box_hi[:, None]
        xe, ze, ye = x[..., None], z[..., None], yref[..., None]
        step = self.step_h.view(-1, *([1] * x.dim())) if step is None else step[..., None]
        k = torch.arange(N_BOX, device=self.dev)
        inb = self.box_on[:, None] & (xe >= lo[..., 0]) & (xe <= hi[..., 0]) & (ze >= lo[..., 2]) & (ze <= hi[..., 2]) & (k != skip)
        hb = torch.where(inb & (hi[..., 1] <= ye + step), hi[..., 1], -INF)
        hw, inw, tan = self._wedge_h(x, z)
        follow = (prev_sup[..., None] == 1 + N_BOX + torch.arange(N_WED, device=self.dev)) if prev_sup is not None else False
        hw = torch.where(inw & ((hw <= ye + step) | follow), hw, -INF)
        pl, ph = self.pit_lo[:, None], self.pit_hi[:, None]
        inp = self.pit_on[:, None] & (xe > pl[..., 0]) & (xe < ph[..., 0]) & (ze > pl[..., 1]) & (ze < ph[..., 1])
        base = torch.where(inp, -self.pit_d[:, None], torch.zeros_like(xe)).amin(-1)
        h, kind = torch.cat([base[..., None], hb, hw], -1).max(-1)
        slope = torch.where(kind > N_BOX, tan.gather(-1, (kind - 1 - N_BOX).clamp(min=0)[..., None]).squeeze(-1).atan(), torch.zeros_like(h))
        return h, kind, slope

    def _pit_walls(self, x, z, below, r):
        # a body below the floor stays inside the pit it is in: pit walls are solid
        pl, ph = self.pit_lo[:, None], self.pit_hi[:, None]
        xe, ze = x[..., None], z[..., None]
        inq = self.pit_on[:, None] & (xe > pl[..., 0]) & (xe < ph[..., 0]) & (ze > pl[..., 1]) & (ze < ph[..., 1])
        idx = inq.int().argmax(-1, keepdim=True)[..., None].expand(*inq.shape[:-1], 1, 2)
        lo, hi = pl.expand(*inq.shape, 2).gather(-2, idx).squeeze(-2), ph.expand(*inq.shape, 2).gather(-2, idx).squeeze(-2)
        m = torch.minimum(r[..., None] if torch.is_tensor(r) else torch.full_like(lo, r), (hi - lo) / 2 - 1e-3)
        return lo + m, hi - m, inq.any(-1) & below

    def _inside(self, x, z, r):
        a = self.arena[(slice(None),) + (None,) * (x.dim() - 1)]
        return (torch.minimum(torch.maximum(x, a[..., 0] + r), a[..., 2] - r),
                torch.minimum(torch.maximum(z, a[..., 1] + r), a[..., 3] - r))

    def _push(self, x, z, yb, r, step, head):
        # resolves overlap that motion did not cause (respawn, a moved crate, falling past an edge); motion itself is swept
        lo, hi = self.box_lo[:, None], self.box_hi[:, None]
        xe, ze = x[..., None], z[..., None]
        blk = self.box_on[:, None] & (hi[..., 1] > (yb + step)[..., None]) & (lo[..., 1] < head[..., None])
        qx = torch.maximum(torch.minimum(xe, hi[..., 0]), lo[..., 0])
        qz = torch.maximum(torch.minimum(ze, hi[..., 2]), lo[..., 2])
        dx, dz = xe - qx, ze - qz
        d = torch.hypot(dx, dz)
        faces = torch.stack([xe - lo[..., 0], hi[..., 0] - xe, ze - lo[..., 2], hi[..., 2] - ze], -1)
        fmin, fi = faces.min(-1)
        inside = d < 1e-6
        nx = torch.where(inside, torch.where(fi == 0, -1.0, torch.where(fi == 1, 1.0, 0.0)), dx / d.clamp(min=1e-6))
        nz = torch.where(inside, torch.where(fi == 2, -1.0, torch.where(fi == 3, 1.0, 0.0)), dz / d.clamp(min=1e-6))
        pen = torch.where(inside, fmin + r[..., None], (r[..., None] - d).clamp(min=0)) * blk
        pen = torch.where(pen > 0, pen + 2e-3, pen)
        return x + (nx * pen).sum(-1), z + (nz * pen).sum(-1)

    def _sweep(self, x, z, dx, dz, yb, r, step, head, it=2):
        # a circle at foot height yb moves by (dx, dz): boxes taller than step and lower than head stop it at the first face it
        # would cross, then it slides; a box overhead is the vertical motion's business (it bonks the head)
        # each box grown by r along one axis at a time (a rounded box without its corner disks), so a body beside a corner is
        # never taken for one already inside
        bl, bh, rr = self.box_lo[:, None, :, ::2], self.box_hi[:, None, :, ::2], r[..., None, None]
        ex, ez = torch.tensor([1.0, 0.0], device=self.dev), torch.tensor([0.0, 1.0], device=self.dev)
        lo, hi = torch.cat([bl - rr * ex, bl - rr * ez], -2), torch.cat([bh + rr * ex, bh + rr * ez], -2)
        blk = self.box_on[:, None] & (self.box_hi[:, None, :, 1] > (yb + step)[..., None]) & (self.box_lo[:, None, :, 1] < head[..., None])
        blk = torch.cat([blk, blk], -1)
        hit, nx, nz = torch.zeros_like(x, dtype=torch.bool), torch.zeros_like(x), torch.zeros_like(x)
        for _ in range(it):
            dl = torch.hypot(dx, dz)
            tn, tf, ax = slab(torch.stack([x, z], -1)[..., None, :], torch.stack([dx, dz], -1)[..., None, :], lo, hi)
            ok = blk & (tn <= tf) & (tf >= 0) & (tn < 1) & (tn * dl[..., None] > -1e-4) & (dl[..., None] > 1e-6)
            th, k = torch.where(ok, tn, 2.0).min(-1)
            h = th < 1.5
            a = ax.gather(-1, k[..., None]).squeeze(-1)
            tt = torch.where(h, (th - 1e-3 / dl.clamp(min=1e-6)).clamp(min=0), 1.0)
            x, z = x + dx * tt, z + dz * tt
            nx = torch.where(h, torch.where(a == 0, -dx.sign(), 0.0), nx)
            nz = torch.where(h, torch.where(a == 1, -dz.sign(), 0.0), nz)
            dx = torch.where(h & (a == 0), 0.0, dx * (1 - tt))
            dz = torch.where(h & (a == 1), 0.0, dz * (1 - tt))
            hit = hit | h
        return x, z, hit, nx, nz

    # ---------------------------------------------------------------- physics, one 0.1 s tick
    def _tick(self, pad):
        n, dev, ev = self.n, self.dev, {k: torch.zeros(self.n, dtype=torch.bool, device=self.dev) for k in EVENTS}
        btn = pad[:, 1:1 + self.nb] > 0
        press = (btn & ~self.prev_btn).gather(1, self.btn_fn) & self.fn_on  # a switched-off ability leaves its buttons dead
        held = (btn.gather(1, self.btn_fn) & self.fn_on).float()
        self.prev_btn = btn
        self.paused ^= press[:, PAUSE]
        ev["pause"] = press[:, PAUSE]
        live = ~self.paused
        trig_dlg = self.allow_dialog & live & (self.fade_t == 0) & (self.dialog_left == 0) & (self.ep_t == self.dialog_at)
        self.dialog_left = torch.where(trig_dlg, torch.full_like(self.dialog_left, 2), self.dialog_left)
        dlg_adv = live & (self.dialog_left > 0) & (press[:, JUMP] | press[:, INTERACT])
        self.dialog_left = (self.dialog_left - dlg_adv.long()).clamp(min=0)
        ev["dialog"] = dlg_adv
        ctl = live & (self.fade_t == 0) & (self.dialog_left == 0)
        stun = self.stun > 0
        dtw, dta = DT * live.float(), DT * ctl.float()
        cf = (ctl & ~stun).float()
        g = self.grav

        s = self.stick[pad[:, 0].clamp(0, CELLS - 1)]
        sx, sy = s[:, 0] * self.mirror, s[:, 1]
        cr, sr = self.stick_rot.cos(), self.stick_rot.sin()
        rx, ry = (sx * cr - sy * sr) * cf, (sx * sr + sy * cr) * cf
        strafe, turn = (held[:, STRAFE_R] - held[:, STRAFE_L]) * cf, (held[:, CAM_R] - held[:, CAM_L]) * cf
        tank, fp = self.ctrl_mode == 1, self.cam_kind == 0
        # turning: the tank stick turns at its ring's rate (inner ring slow, outer fast), camera buttons turn a first-person
        # view; turn inertia smooths the rate
        rate = torch.where(s.norm(dim=-1) > 0.75, self.turn_fast, 2 * self.turn_slow) * rx * self.can[:, 0]
        target = torch.where(tank, rate, 0.0) + torch.where(fp, turn * self.turn_fast, 0.0)
        self.yaw_rate = self.yaw_rate + (target - self.yaw_rate) * (1 - torch.exp(-dta / self.turn_tau.clamp(min=1e-3)))
        self.yaw = self.yaw + self.yaw_rate * ctl
        ref = torch.where(tank | fp, self.yaw, self.cam_yaw)
        lat = torch.where(tank, strafe, rx + strafe)
        mx, mz = (ry * ref.sin() + lat * ref.cos()) * self.can[:, 1], (ry * ref.cos() - lat * ref.sin()) * self.can[:, 1]
        mag = torch.hypot(mx, mz)
        mx, mz = mx / mag.clamp(min=1), mz / mag.clamp(min=1)
        moving = mag > 0.1
        # camera-relative third person: the avatar turns toward the stick first and accelerates as it comes to face it
        rel = ~tank & ~fp & moving
        lim = self.face_v * dta
        heading = torch.atan2(mx, mz)
        self.yaw = wrap(torch.where(rel, self.yaw + torch.maximum(torch.minimum(wrap(heading - self.yaw), lim), -lim), self.yaw))
        thrust = torch.where(rel, wrap(heading - self.yaw).cos().clamp(min=0) ** 2, 1.0)
        mx, mz = mx * thrust, mz * thrust

        vx, vy, vz = self.vel.unbind(-1)
        g0 = self.grounded
        x0, y0, z0 = self.pos.unbind(-1)
        in_w = (self.pit_on & self.pit_water & (x0[:, None] > self.pit_lo[..., 0]) & (x0[:, None] < self.pit_hi[..., 0])
                & (z0[:, None] > self.pit_lo[..., 1]) & (z0[:, None] < self.pit_hi[..., 1])).any(1) & (y0 < -0.1)
        self.in_water = in_w
        speed = self.move_v * (1 + (self.dash_mul - 1) * held[:, DASH] * cf) * torch.where(in_w, 0.55, 1.0)
        steep = g0 & ~in_w & (self.slope > self.traction)
        tau = torch.where(g0 | in_w, torch.where(moving, self.tau_acc, self.tau_stop), self.tau_acc * 3)
        tau = torch.where(steep | stun, torch.full_like(tau, 0.6), tau)
        ctrl_k = torch.where(steep, 0.15, 1.0)
        blend = 1 - torch.exp(-dta / tau)
        vx = vx + (mx * speed * ctrl_k - vx) * blend - torch.where(steep, g * self.slope.sin() * dta, 0.0)
        vz = vz + (mz * speed * ctrl_k - vz) * blend
        vmag = torch.hypot(vx, vz)
        vx, vz = vx * (11.0 / vmag.clamp(min=11.0)), vz * (11.0 / vmag.clamp(min=11.0))
        jump = press[:, JUMP] & g0 & ~steep & ~in_w & ctl & ~stun  # no push-off from a slope past the traction limit
        ev["jump"] = jump | (in_w & press[:, JUMP] & ctl & ~stun)
        vy = torch.where(jump, self.jump_v, vy)
        # Buoyant water swimming: pressing Jump strokes/leaps upward so body can surface and jump onto land!
        swim_tap = in_w & ctl & ~stun & press[:, JUMP]
        swim_hold = in_w & ctl & ~stun & (held[:, JUMP] > 0.5)
        vy = torch.where(swim_tap, 0.85 * self.jump_v, torch.where(swim_hold, torch.maximum(vy, 0.35 * self.jump_v), vy))
        self.jump_y0 = torch.where(jump, self.pos[:, 1], self.jump_y0)
        self.rising = (self.rising | jump) & (vy > 0) & ~in_w
        # releasing the button cuts the rise, so the apex stays at the tap height (jump_tap x jump_h)
        cut = self.rising & ctl & ~jump & (held[:, JUMP] < 0.5)
        vcap = (2 * g * (self.jump_tap * self.jump_h - (self.pos[:, 1] - self.jump_y0)).clamp(min=0)).sqrt()
        vy = torch.where(cut, torch.minimum(vy, vcap), vy)
        air = ~g0 | jump | in_w
        vy_w = vy * 0.78 - 1.4 * dta
        vy_end = torch.where(in_w, vy_w, torch.where(air, vy - g * dta, torch.zeros_like(vy)))
        y1 = y0 + 0.5 * (vy + vy_end) * dta  # exact for constant gravity, so the apex is jump_h
        yb = torch.maximum(y0, y1)
        step = torch.where((g0 & ~jump) | (in_w & (y1 > -0.55)), self.step_h + torch.where(in_w, 0.45, 0.0), 0.0) + 1e-3

        # crate: pushed along the dominant contact axis; swept, so it stops at anything taller than a step
        cl, ch = self.box_lo[:, CRATE], self.box_hi[:, CRATE]
        ex, ez = x0 + vx * dta, z0 + vz * dta
        qx = torch.maximum(torch.minimum(ex, ch[:, 0]), cl[:, 0])
        qz = torch.maximum(torch.minimum(ez, ch[:, 2]), cl[:, 2])
        touch = (torch.hypot(ex - qx, ez - qz) < BODY_R + 0.02) & (ch[:, 1] > yb + step) & (cl[:, 1] < yb + BODY_H)
        rcx = (x0 - (cl[:, 0] + ch[:, 0]) / 2) / (ch[:, 0] - cl[:, 0])
        rcz = (z0 - (cl[:, 2] + ch[:, 2]) / 2) / (ch[:, 2] - cl[:, 2])
        alx = rcx.abs() >= rcz.abs()
        pdx = torch.where(alx & (vx * rcx < 0), vx * dta * self.push_k, 0.0)
        pdz = torch.where(~alx & (vz * rcz < 0), vz * dta * self.push_k, 0.0)
        d3 = torch.stack([pdx, torch.zeros_like(pdx), pdz], -1) * touch[:, None]
        lo, hi = self.box_lo, self.box_hi
        half = (ch - cl)[:, None, ::2] / 2
        tn, tf, _a = slab(((cl + ch) / 2)[:, None, ::2], d3[:, None, ::2], lo[..., ::2] - half, hi[..., ::2] + half)
        others = torch.arange(N_BOX, device=dev) != CRATE
        hit = self.box_on & others & (hi[..., 1] > cl[:, None, 1] + self.step_h[:, None]) & (lo[..., 1] < ch[:, None, 1]) \
            & (tn <= tf) & (tf >= 0) & (tn < 1) & (tn * d3.norm(dim=-1)[:, None] > -1e-4)
        nl, nh = cl + d3, ch + d3
        whit = self.wed_on & (nl[:, None, 0] < self.wed_hi[..., 0]) & (nh[:, None, 0] > self.wed_lo[..., 0]) \
            & (nl[:, None, 2] < self.wed_hi[..., 2]) & (nh[:, None, 2] > self.wed_lo[..., 2])
        a_ = self.arena
        roomy = (nl[:, 0] >= a_[:, 0] + 0.65) & (nh[:, 0] <= a_[:, 2] - 0.65) & (nl[:, 2] >= a_[:, 1] + 0.65) & (nh[:, 2] <= a_[:, 3] - 0.65)
        moved = touch & ~hit.any(1) & ~whit.any(1) & ((pdx.abs() + pdz.abs()) > 0) & roomy  # no body-sized pocket against an outer wall
        ev["push"] = moved
        d3 = d3 * moved[:, None]
        cl, ch = cl + d3, ch + d3
        ccx, ccz = (cl[:, 0] + ch[:, 0]) / 2, (cl[:, 2] + ch[:, 2]) / 2
        cgh = self._ground(ccx[:, None], ccz[:, None], cl[:, 1:2], skip=CRATE)[0][:, 0]
        self.crate_vy = torch.where(cl[:, 1] > cgh + 1e-3, self.crate_vy - g * dtw, torch.zeros_like(cgh))
        cy = torch.maximum(cl[:, 1] + self.crate_vy * dtw, cgh)
        lost = (cy < -0.5) & (cy <= cgh + 1e-3)
        dy = torch.where(lost, self.crate_spawn[:, 1] - cl[:, 1], cy - cl[:, 1])
        sh = torch.where(lost[:, None], self.crate_spawn - cl, torch.stack([torch.zeros_like(dy), dy, torch.zeros_like(dy)], -1))
        self.box_lo[:, CRATE], self.box_hi[:, CRATE] = cl + sh, ch + sh

        # avatar: 3 swept substeps. An entity shoves it (capped, and swept like any motion); pit walls hold a body that is
        # below the rim or has left the ground over a pit; wedges cannot be entered from a tall side
        rb = torch.full_like(x0, BODY_R)
        head = (y0 + BODY_H)[:, None]
        px, pz = self._push(x0[:, None], z0[:, None], yb[:, None], rb[:, None], step[:, None], head)
        x, z = (t[:, 0] for t in self._sweep(x0[:, None], z0[:, None], px - x0[:, None], pz - z0[:, None], yb[:, None], rb[:, None], step[:, None], head, it=1)[:2])
        x, z = self._inside(x, z, BODY_R)
        on_w = self.sup[:, None] == 1 + N_BOX + torch.arange(N_WED, device=dev)
        ent_solid = self.ent_on & (self.ent_state != DISABLED) & (yb[:, None] < 2 * self.ent_r)
        left = torch.zeros_like(g0)
        for _ in range(3):
            ex_, ez_ = x[:, None] - self.ent_pos[..., 0], z[:, None] - self.ent_pos[..., 2]
            dd = torch.hypot(ex_, ez_).clamp(min=1e-4)
            pen = ((BODY_R + self.ent_r - dd).clamp(min=0) * ent_solid).clamp(max=0.15)
            ddx, ddz = vx * dta / 3 + (ex_ / dd * pen).sum(1), vz * dta / 3 + (ez_ / dd * pen).sum(1)
            qlo, qhi, deep = (t[:, 0] for t in self._pit_walls(x[:, None], z[:, None], ((y0 < -step) | left)[:, None], BODY_R))
            deep = deep & ~(in_w & (y1 >= -0.55))  # swimming near the surface can exit onto the bank/bridge!
            nx, nz = (t[:, 0] for t in self._sweep(x[:, None], z[:, None], ddx[:, None], ddz[:, None], yb[:, None], rb[:, None], step[:, None], head)[:2])
            nx = torch.where(deep, torch.minimum(torch.maximum(nx, qlo[..., 0]), qhi[..., 0]), nx)
            nz = torch.where(deep, torch.minimum(torch.maximum(nz, qlo[..., 1]), qhi[..., 1]), nz)
            pl, ph, lo_, hi_ = self.pit_lo, self.pit_hi, self.box_lo, self.box_hi
            over = (self.pit_on & (nx[:, None] > pl[..., 0]) & (nx[:, None] < ph[..., 0]) & (nz[:, None] > pl[..., 1]) & (nz[:, None] < ph[..., 1])
                    & (self.pit_d > self.step_h[:, None])).any(1)
            cover = (self.box_on & (nx[:, None] >= lo_[..., 0]) & (nx[:, None] <= hi_[..., 0]) & (nz[:, None] >= lo_[..., 2]) & (nz[:, None] <= hi_[..., 2])
                     & ((hi_[..., 1] - y0[:, None]).abs() <= self.step_h[:, None])).any(1)
            left = left | (g0 & ~jump & over & ~cover)  # stepped off the rim over a pit: from here on its walls hold the body
            hw, inw, _t = self._wedge_h(nx[:, None], nz[:, None])
            bad = (inw[:, 0] & ~on_w & (hw[:, 0] > (yb + step)[:, None])).any(1)
            x, z = self._inside(torch.where(bad, x, nx), torch.where(bad, z, nz), BODY_R)
        vx = torch.where(ctl, (x - x0) / DT, vx)
        vz = torch.where(ctl, (z - z0) / DT, vz)

        gh, sup, slope = (t[:, 0] for t in self._ground(x[:, None], z[:, None], yb[:, None], self.sup[:, None], step=step[:, None]))
        keep = g0 & ~jump & ((gh >= y0 - self.step_h) | ((sup == self.sup) & (sup > N_BOX)))
        drop = g0 & ~jump & ~keep  # the support vanished during this tick, so gravity already acts on it
        vy_end = torch.where(drop, -g * dta, vy_end)
        y1 = torch.where(drop, y0 - 0.5 * g * dta * dta, y1)
        land = ~keep & (vy_end <= 0) & (y1 <= gh)  # an airborne body lands only on supports at or below its foot
        grounded = land | keep
        y = torch.where(grounded | (y1 < gh), gh, y1)
        vy = torch.where(grounded, torch.zeros_like(vy_end), vy_end)
        top = torch.where(g0, torch.maximum(y0, y), torch.maximum(self.air_top, y))  # highest point since leaving the ground
        fall_h = torch.where(grounded & ~g0 & ctl, top - y, 0.0)
        self.air_top = torch.where(ctl, top, self.air_top)
        inb = self.box_on & (x[:, None] >= lo[..., 0]) & (x[:, None] <= hi[..., 0]) & (z[:, None] >= lo[..., 2]) & (z[:, None] <= hi[..., 2])
        roof = torch.where(inb & (lo[..., 1] >= y0[:, None] + BODY_H - 0.05), lo[..., 1], INF).amin(1)
        roof = torch.minimum(roof, self.ceil_h)
        bonk = (vy > 0) & (y + BODY_H > roof)
        y = torch.where(bonk, roof - BODY_H, y)
        vy = torch.where(bonk, torch.zeros_like(vy), vy)
        self.grounded = torch.where(live, grounded, self.grounded)
        self.sup = torch.where(live, sup, self.sup)
        self.slope = torch.where(live, slope, self.slope)
        cy_ = self.cam_yaw
        self.pos = torch.where(ctl[:, None], torch.stack([x, y, z], -1), self.pos)
        self.vel = torch.where(ctl[:, None], torch.stack([vx, vy, vz], -1), self.vel)
        x, y, z = self.pos.unbind(-1)
        pd = torch.where(sup > 0, self.box_mat.gather(1, (sup - 1).clamp(0, N_BOX - 1)[:, None]).squeeze(1), GROUND)
        pdist = torch.hypot((self.pit_lo[..., 0] - x[:, None]).clamp(min=0) + (x[:, None] - self.pit_hi[..., 0]).clamp(min=0),
                            (self.pit_lo[..., 1] - z[:, None]).clamp(min=0) + (z[:, None] - self.pit_hi[..., 1]).clamp(min=0))
        safe = ctl & self.grounded & (((sup == 0) & (gh > -0.01)) | ((sup > 0) & (sup <= N_BOX) & ((pd == PLATM) | (pd == SWITCHM) | (pd == WALL)))) \
            & ((pdist > 0.9) | ~self.pit_on).all(1)
        self.safe_pos = torch.where(safe[:, None], self.pos, self.safe_pos)

        # camera
        spd = torch.hypot(self.vel[:, 0], self.vel[:, 2])
        stepped = (press[:, CAM_R].float() - press[:, CAM_L].float()) * self.cam_step * cf
        cy = cy_ + torch.where(self.cam_step > 0, stepped, turn * self.turn_fast)
        cy = cy + torch.where((self.cam_kind == 1) & (spd > 0.5), self.follow * wrap(self.yaw - cy), 0.0) * ctl.float()
        self.cam_yaw = wrap(torch.where(fp, self.yaw, cy))

        # balls: interact grabs a ball in reach and in front, or throws the held one
        fx, fz = self.yaw.sin(), self.yaw.cos()
        ia = press[:, INTERACT] & ctl & ~stun
        holding = self.held >= 0
        bp = b_prev = self.ball_pos
        rbx, rbz = bp[..., 0] - x[:, None], bp[..., 2] - z[:, None]
        bd = torch.hypot(rbx, rbz)
        bidx = torch.arange(N_BALL, device=dev)
        can = self.ball_on & (bd < BODY_R + self.ball_r + 0.6) & (rbx * fx[:, None] + rbz * fz[:, None] > 0.5 * bd) \
            & (bp[..., 1] > y[:, None] - 0.5) & (bp[..., 1] < y[:, None] + BODY_H + 0.3)
        grab = ia & ~holding & can.any(1)
        throw = ia & holding
        pick = torch.where(can, -bd, -INF).argmax(1)
        ev["grab"], ev["throw"] = grab, throw
        tv = torch.stack([fx * self.throw_v + self.vel[:, 0], self.throw_up + self.vel[:, 1].clamp(min=0), fz * self.throw_v + self.vel[:, 2]], -1)
        thrown = throw[:, None] & (bidx == self.held[:, None])
        self.ball_vel = torch.where(thrown[..., None], tv[:, None], self.ball_vel)
        self.held = torch.where(grab, pick, torch.where(throw, -1, self.held))
        hold = bidx == self.held[:, None]
        free = self.ball_on & ~hold & live[:, None]
        bv = self.ball_vel.clone()
        bv[..., 1] = bv[..., 1] - g[:, None] * dtw[:, None]
        bp = bp.clone()
        br, bb = self.ball_r, bp[..., 1] - self.ball_r
        eps = torch.full_like(br, 1e-3)
        blo, bhi, bdeep = self._pit_walls(bp[..., 0], bp[..., 2], bb < -0.05, br)
        bt = bb + 2 * br
        px_, pz_ = self._push(bp[..., 0], bp[..., 2], bb, br, eps, bt)
        px_, pz_, hitw, nrx, nrz = self._sweep(px_, pz_, bv[..., 0] * dtw[:, None], bv[..., 2] * dtw[:, None], bb, br, eps, bt, it=1)
        vn = (bv[..., 0] * nrx + bv[..., 2] * nrz).clamp(max=0) * hitw
        bv[..., 0], bv[..., 2] = bv[..., 0] - 1.5 * vn * nrx, bv[..., 2] - 1.5 * vn * nrz
        px_, pz_ = self._inside(px_, pz_, br)
        bp[..., 0] = torch.where(bdeep, torch.minimum(torch.maximum(px_, blo[..., 0]), bhi[..., 0]), px_)
        bp[..., 2] = torch.where(bdeep, torch.minimum(torch.maximum(pz_, blo[..., 1]), bhi[..., 1]), pz_)
        by = bp[..., 1] + 0.5 * (self.ball_vel[..., 1] + bv[..., 1]) * dtw[:, None]
        bgh = self._ground(bp[..., 0], bp[..., 2], torch.maximum(bb, by - br), step=eps)[0]
        land_b = by - br <= bgh
        bounce = land_b & (bv[..., 1] < -2.0)
        bv[..., 1] = torch.where(land_b, torch.where(bounce, -0.45 * bv[..., 1], torch.zeros_like(by)), bv[..., 1])
        bp[..., 1] = torch.where(land_b, bgh + br, by)
        fr = torch.where(land_b & ~bounce, torch.exp(-dtw / 0.6)[:, None], torch.ones_like(by))
        bv[..., 0], bv[..., 2] = bv[..., 0] * fr, bv[..., 2] * fr
        lostb = land_b & (bgh < -0.5)
        bp = torch.where(lostb[..., None], self.ball_spawn, bp)
        bv = torch.where(lostb[..., None], torch.zeros_like(bv), bv)
        # the carried ball is cast from the body centre toward the hand, so it never ends past a face
        hy = (y + 0.95)[:, None].expand_as(br)
        reach = BODY_R + 0.15 + br
        rc = br.clamp(max=BODY_R - 0.02)  # the body centre is always outside this radius of every box, so the cast cannot start inside one
        cx_, cz_ = self._sweep(x[:, None].expand_as(br), z[:, None].expand_as(br), fx[:, None] * reach, fz[:, None] * reach, hy - br, rc, eps, hy + br, it=1)[:2]
        cx_, cz_ = self._inside(cx_, cz_, br)
        carry = torch.stack([cx_, hy, cz_], -1)
        self.ball_pos = torch.where(hold[..., None], carry, torch.where(free[..., None], bp, self.ball_pos))
        self.ball_vel = torch.where(hold[..., None], self.vel[:, None], torch.where(free[..., None], bv, self.ball_vel))

        # entities: patrol -> pursue -> wind up (facing locked) -> lunge -> recover; disabled from behind or by a thrown ball
        ep, eyaw, st, et = self.ent_pos, self.ent_yaw, self.ent_state, self.ent_t
        act = self.ent_on & (st != DISABLED) & live[:, None]
        tx, tz = x[:, None] - ep[..., 0], z[:, None] - ep[..., 2]
        dist = torch.hypot(tx, tz)
        hl, hh = self.ent_home_lo, self.ent_home_hi
        home = (x[:, None] > hl[..., 0] - 1) & (x[:, None] < hh[..., 0] + 1) & (z[:, None] > hl[..., 1] - 1) & (z[:, None] < hh[..., 1] + 1)
        aware = act & home & (y[:, None].abs() < 1.0) & (dist < self.ent_sight) & (self.fade_t == 0)[:, None]
        r2 = (torch.bitwise_right_shift(_h32(self.wkey[:, None] ^ _h32(self.ep_t[:, None] * 4 + torch.arange(4, device=dev))), 8).float()
              / 16777216.0).view(n, N_ENT, 2)
        wpd = torch.hypot(self.ent_wp[..., 0] - ep[..., 0], self.ent_wp[..., 1] - ep[..., 2])
        self.ent_wp = torch.where(((wpd < 0.5) & live[:, None])[..., None], hl + r2 * (hh - hl), self.ent_wp)
        tang = torch.where(aware, torch.atan2(tx, tz), torch.atan2(self.ent_wp[..., 0] - ep[..., 0], self.ent_wp[..., 1] - ep[..., 2]))
        dang = wrap(tang - eyaw)
        patrol = act & (st == PATROL)
        elim = 2.5 * dtw[:, None]
        eyaw = torch.where(patrol, wrap(eyaw + torch.maximum(torch.minimum(dang, elim), -elim)), eyaw)
        efx, efz = eyaw.sin(), eyaw.cos()
        step_e = torch.where(patrol & (dang.abs() < 1.0), self.ent_v, torch.where(act & (st == LUNGE), self.ent_lv, 0.0)) * dtw[:, None]
        nex = torch.maximum(torch.minimum(ep[..., 0] + efx * step_e, hh[..., 0]), hl[..., 0])
        nez = torch.maximum(torch.minimum(ep[..., 2] + efz * step_e, hh[..., 1]), hl[..., 1])
        clipped = ((nex - ep[..., 0] - efx * step_e).abs() + (nez - ep[..., 2] - efz * step_e).abs()) > 1e-4
        ntx, ntz = x[:, None] - nex, z[:, None] - nez
        hit_e = act & (st == LUNGE) & (torch.hypot(ntx, ntz) < self.ent_r + BODY_R + 0.15) & ((ntx * efx + ntz * efz) > -0.2 * self.ent_r) \
            & (y[:, None].abs() < 1.2) & ctl[:, None]
        et = et - live[:, None].long()
        start = patrol & aware & (dist < self.ent_range) & (wrap(torch.atan2(tx, tz) - eyaw).abs() < 0.35)
        st = torch.where(start, WIND, st)
        et = torch.where(start, self.ent_tw, et)
        go = act & (st == WIND) & (et <= 0)
        st, et = torch.where(go, LUNGE, st), torch.where(go, self.ent_tl, et)
        stop = act & (st == LUNGE) & ((et <= 0) | clipped) & ~go
        st, et = torch.where(stop, RECOVER, st), torch.where(stop, self.ent_tr, et)
        back = act & (st == RECOVER) & (et <= 0)
        st = torch.where(back, PATROL, st)
        behind = (tx * efx + tz * efz) < -0.3 * dist
        facing = -(tx * fx[:, None] + tz * fz[:, None]) > 0.5 * dist
        dis = (ia & ~grab & ~holding)[:, None] & act & (dist < self.ent_r + BODY_R + 0.7) & behind & facing & (y[:, None].abs() < 1.2)
        bfree = (self.ball_on & ~hold)[..., None] & (self.ball_vel.norm(dim=-1) > 3.0)[..., None]
        ec = (ep + torch.stack([torch.zeros_like(efx), self.ent_r, torch.zeros_like(efx)], -1))[:, None]
        seg = (self.ball_pos - b_prev)[:, :, None]
        tq = (((ec - b_prev[:, :, None]) * seg).sum(-1) / (seg * seg).sum(-1).clamp(min=1e-9)).clamp(0, 1)
        bdist = (b_prev[:, :, None] + seg * tq[..., None] - ec).norm(dim=-1)
        bhit = bfree & act[:, None] & (bdist < self.ball_r[..., None] + self.ent_r[:, None])
        self.ball_vel = torch.where(bhit.any(2)[..., None], -0.3 * self.ball_vel, self.ball_vel)
        dis = dis | bhit.any(1)
        st = torch.where(dis, DISABLED, st)
        ev["disable"] = dis.any(1)
        self.ent_pos = torch.stack([nex, ep[..., 1], nez], -1)
        self.ent_yaw, self.ent_state, self.ent_t = eyaw, st, et

        # switch latches on anything resting on it; the gate sinks into the floor
        sl, shh = self.box_lo[:, SWITCH], self.box_hi[:, SWITCH]

        def on_plate(px, pz, pyb):
            return (px > sl[:, None, 0]) & (px < shh[:, None, 0]) & (pz > sl[:, None, 2]) & (pz < shh[:, None, 2]) & (pyb < 0.3)

        cl, ch = self.box_lo[:, CRATE], self.box_hi[:, CRATE]
        pressed = (on_plate(x[:, None], z[:, None], y[:, None])[:, 0] & self.grounded) \
            | (on_plate(((cl[:, 0] + ch[:, 0]) / 2)[:, None], ((cl[:, 2] + ch[:, 2]) / 2)[:, None], cl[:, 1:2])[:, 0] & self.box_on[:, CRATE]) \
            | (on_plate(self.ball_pos[..., 0], self.ball_pos[..., 2], self.ball_pos[..., 1] - self.ball_r) & self.ball_on).any(1)
        pressed = pressed & live
        ev["switch"] = pressed & ~self.sw_on
        self.sw_on = self.sw_on | pressed
        self.box_hi[:, SWITCH, 1] = torch.where(self.sw_on, 0.04, 0.12)
        gt = (self.box_hi[:, GATE, 1] - torch.where(self.sw_on, self.gate_full / self.gate_t * dtw, 0.0)).clamp(min=0)
        self.box_hi[:, GATE, 1] = gt
        self.box_on[:, GATE] &= gt > 0.02

        # collectibles
        cp = self.col_pos
        got = self.col_left & ctl[:, None] & (torch.hypot(cp[..., 0] - x[:, None], cp[..., 2] - z[:, None]) < BODY_R + 0.35) \
            & (cp[..., 1] > y[:, None] - 0.3) & (cp[..., 1] < y[:, None] + BODY_H + 0.3)
        self.col_left = self.col_left & ~got
        self.collected = self.collected + got.sum(1)
        ev["pickup"] = got.any(1)

        # damage, falls, death, fade and respawn in the same world
        hurt = hit_e.any(1) & (self.invuln == 0)
        hi_e = hit_e.int().argmax(1)
        kdir = eyaw.gather(1, hi_e[:, None]).squeeze(1)
        kb = self.ent_lv.gather(1, hi_e[:, None]).squeeze(1).clamp(max=10.0) * 0.8
        self.vel = torch.where(hurt[:, None], torch.stack([kdir.sin() * kb, 0.4 * kb, kdir.cos() * kb], -1), self.vel)
        self.grounded = self.grounded & ~hurt
        inp = self.pit_on & (self.pos[:, None, 0] > self.pit_lo[..., 0]) & (self.pos[:, None, 0] < self.pit_hi[..., 0]) \
            & (self.pos[:, None, 2] > self.pit_lo[..., 1]) & (self.pos[:, None, 2] < self.pit_hi[..., 1])
        fall = ctl & self.grounded & (self.sup == 0) & (self.pos[:, 1] < -0.1) & (inp & self.pit_haz).any(1)
        fdmg = ((fall_h - self.hurt_h) / self.hurt_h).clamp(0, 1) * ~fall * ~in_w  # landing in water cushions fall
        air_dmg = torch.where(in_w & (self.pos[:, 1] < -0.9) & ctl, 0.04 * dta, torch.zeros_like(dta))
        self.health = self.health - self.dmg_ent * hurt - (inp * self.pit_dmg).amax(1) * fall - fdmg - air_dmg
        hurt = hurt | (fdmg > 0)
        self.stun = torch.where(hurt, 4, self.stun)
        self.invuln = torch.where(hurt, 15, self.invuln)
        self.hurt_t = torch.where(hurt | fall, 2, self.hurt_t)
        dead = ctl & (self.health <= 0)
        # Walkable portal fade-to-black transition (two-way doorway between outdoor courtyard and indoor chamber!)
        p_dist = torch.hypot(self.pos[:, 0] - self.portal_pos[:, 0], self.pos[:, 2] - self.portal_pos[:, 2])
        enter_p = self.portal_on & ctl & ~dead & ~fall & (self.portal_cd == 0) & (p_dist < 0.95) & (self.pos[:, 1].abs() < 1.2)
        start_fade = fall | dead | enter_p
        self.fade_t = torch.where(start_fade, 2 * FADE, self.fade_t)
        self.fade_kind = torch.where(start_fade, torch.where(dead, 2, torch.where(enter_p, 3, 1)), self.fade_kind)
        dropped = (fall | dead)[:, None] & (torch.arange(N_BALL, device=dev) == self.held[:, None])
        self.ball_vel = torch.where(dropped[..., None], torch.zeros_like(self.ball_vel), self.ball_vel)
        self.held = torch.where(fall | dead, -1, self.held)
        ev.update(hurt=hurt | fall, fall=fall, death=dead, portal=enter_p)
        self.fade_t = (self.fade_t - (live & ~start_fade).long()).clamp(min=0)
        resp = live & (self.fade_t == FADE) & ~start_fade
        die = resp & (self.fade_kind == 2)
        port = resp & (self.fade_kind == 3)
        self.pos = torch.where(resp[:, None], torch.where(port[:, None], self.portal_dst, torch.where(die[:, None], self.start_pos, self.safe_pos)), self.pos)
        self.vel = torch.where(resp[:, None], torch.zeros_like(self.vel), self.vel)
        self.yaw = torch.where(port, self.portal_yaw, torch.where(die, self.start_yaw, self.yaw))
        self.cam_yaw = torch.where(port, self.portal_yaw, torch.where(die, self.start_yaw, self.cam_yaw))
        if bool(port.any()):
            old_p = self.portal_pos[port].clone()
            self.portal_pos[port] = self.portal_dst[port]
            self.portal_dst[port] = old_p
            self.portal_yaw[port] = wrap(self.portal_yaw[port] + math.pi)
            self.portal_cd[port] = 50
        self.portal_cd = (self.portal_cd - live.long()).clamp(min=0)
        self.health = torch.where(die, torch.ones_like(self.health), self.health)
        self.lives_left = self.lives_left - (die & (self.lives > 0)).long()
        self.over = die & (self.lives > 0) & (self.lives_left <= 0)
        self.grounded = self.grounded | resp
        self.sup = torch.where(resp, 0, self.sup)
        self.invuln = torch.where(resp & ~port, 20, self.invuln)
        ev["respawn"] = resp & ~port
        dec = live.long()
        self.invuln, self.hurt_t, self.stun = ((t - dec).clamp(min=0) for t in (self.invuln, self.hurt_t, self.stun))
        self.ev = ev
        for k in EVENTS:
            self.counts[k] += ev[k]
        self.anim = self.anim + live.float()
        self.gait = self.gait + torch.hypot(self.vel[:, 0], self.vel[:, 2]) * dtw * 2 * math.pi / 1.2

        dp = self.pos - torch.stack([x0, y0, z0], -1)
        cfx, cfz = cy_.sin(), cy_.cos()
        self.ego = torch.stack([dp[:, 0] * cfx + dp[:, 2] * cfz, dp[:, 0] * cfz - dp[:, 2] * cfx, dp[:, 1], wrap(self.cam_yaw - cy_)], -1)
        self.blocked = ctl & ((torch.hypot(rx, ry) > 0.35) | (strafe != 0)) & (torch.hypot(dp[:, 0], dp[:, 2]) < 0.14)

    # ---------------------------------------------------------------- rendering
    def _camera(self):
        x, y, z = self.pos.unbind(-1)
        fp = self.cam_kind == 0
        cfx, cfz = self.cam_yaw.sin(), self.cam_yaw.cos()
        pivot = torch.stack([x, y.clamp(min=0) + 1.2, z], -1)
        # the nominal boom and two craned-up ones: a blocked camera rises over the avatar instead of collapsing into it
        L = torch.hypot(self.cam_dist, self.cam_h)
        el = torch.stack([torch.atan2(self.cam_h, self.cam_dist), torch.full_like(x, 1.0), torch.full_like(x, 1.4)], 1)
        up = torch.minimum(L[:, None] * el.sin(), (self.ceil_h - 0.25 - pivot[:, 1])[:, None])
        seg = torch.stack([-cfx[:, None] * L[:, None] * el.cos(), up, -cfz[:, None] * L[:, None] * el.cos()], -1)
        o, sg = pivot[:, None, None], seg[:, :, None]
        tn, tf, _a = slab(o, sg, self.box_lo[:, None], self.box_hi[:, None])
        tb = torch.where(self.box_on[:, None] & (tn < tf) & (tf > 0) & (tn < 1), tn.clamp(min=0), 1.0).amin(-1)
        wl, wh = self.wed_lo[:, None], self.wed_hi[:, None]
        tn, tf, _a = slab(o, sg, wl, wh)
        tan = (wh[..., 1] - wl[..., 1]) / (wh[..., 0] - wl[..., 0]).clamp(min=1e-3)
        den = seg[..., 1:2] - tan * seg[..., 0:1]
        num = wl[..., 1] - tan * wl[..., 0] - (pivot[:, None, 1:2] - tan * pivot[:, None, 0:1])
        tpl = sdiv(num, den)
        tn = torch.where(den < 0, torch.maximum(tn, tpl), tn)
        tf = torch.where(den > 0, torch.minimum(tf, tpl), tf)
        okw = self.wed_on[:, None] & (tn < tf) & (tf > 0) & (tn < 1) & ~((den.abs() < 1e-6) & (num < 0))
        tw = torch.where(okw, tn.clamp(min=0), 1.0).amin(-1)
        length = seg.norm(dim=-1)
        tc = (torch.minimum(tb, tw) - 0.3 / length).clamp(min=0.0)
        clear = tc * length
        pick = torch.where(clear[:, 0] >= torch.minimum(length[:, 0], torch.full_like(x, 1.5)) - 1e-3, 0, clear.argmax(1))
        cam3 = pivot + (seg * tc[..., None]).gather(1, pick[:, None, None].expand(-1, 1, 3)).squeeze(1)
        cam3 = torch.cat([cam3[:, :1], torch.minimum(cam3[:, 1:2], self.ceil_h[:, None] - 0.25), cam3[:, 2:]], 1)
        cp = self.cam_pitch
        ro = torch.where(fp[:, None], torch.stack([x, y + self.eye_h, z], -1), cam3)
        ahead = torch.stack([cfx, torch.full_like(x, -0.3), cfz], -1)
        near = (pivot - cam3).norm(dim=-1)
        to_av = torch.where((near < 0.05)[:, None], ahead, pivot - cam3)
        look = torch.where(fp[:, None], torch.stack([cfx * cp.cos(), cp.sin(), cfz * cp.cos()], -1), to_av)
        f = look / look.norm(dim=-1, keepdim=True)
        r = torch.stack([f[:, 2], torch.zeros_like(x), -f[:, 0]], -1)
        r = r / r.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        return ro, f, r, torch.cross(f, r, dim=-1), ~fp & (near > 0.35)

    def _spheres(self, show):
        n, dev, k = self.n, self.dev, self.anim
        x, y, z = self.pos.unbind(-1)
        fwd = torch.stack([self.yaw.sin(), torch.zeros_like(x), self.yaw.cos()], -1)
        up = torch.tensor([0.0, 1.0, 0.0], device=dev)
        bob = 0.12 * (k[:, None] * 0.6 + torch.arange(N_COL, device=dev) * 1.7).sin()
        st = self.ent_state
        wind, dis = st == WIND, st == DISABLED
        charge = torch.where(wind, (1 - self.ent_t.float() / self.ent_tw.float()).clamp(0, 1), 0.0)
        esy = torch.where(dis, 0.4, 1.0 - 0.35 * charge)
        efw = torch.stack([self.ent_yaw.sin(), torch.zeros_like(self.ent_yaw), self.ent_yaw.cos()], -1)
        ecen = self.ent_pos + up * (self.ent_r * esy)[..., None]
        hot = torch.where((wind & (self.ent_t % 2 == 0))[..., None], torch.tensor([1.0, 0.85, 0.8], device=dev), torch.tensor([1.0, 0.1, 0.05], device=dev))
        heat = torch.where(wind, 0.45 + 0.55 * charge, 0.0)[..., None]
        ecol = self.ent_col + (hot - self.ent_col) * heat
        eface = self.ent_face + (hot - self.ent_face) * heat * 0.8
        ecol = torch.where(dis[..., None], torch.full_like(self.ent_col, 0.35), ecol)
        av = (show & ~((self.invuln > 0) & (self.invuln % 2 == 1)))[:, None]
        gbob = (0.07 * (torch.hypot(self.vel[:, 0], self.vel[:, 2]) / self.move_v).clamp(0, 1) * self.grounded * self.gait.sin().abs())[:, None] * up
        head = self.pos + up * 1.18 + gbob
        cen = torch.cat([self.col_pos + up * bob[..., None], self.ball_pos, self.lamp_pos[:, None], ecen,
                         ecen + efw * (self.ent_r * 0.92)[..., None] + up * 0.05,
                         (self.pos + up * 0.55 + gbob)[:, None], head[:, None], (head + fwd * 0.24)[:, None]], 1)
        one = torch.ones(n, 1, device=dev)
        rad = torch.cat([0.22 * one.expand(n, N_COL), self.ball_r, 0.2 * one, self.ent_r, 0.32 * self.ent_r, 0.3 * one, 0.25 * one, 0.07 * one], 1)
        sy = torch.cat([one.expand(n, N_COL + N_BALL + 1), esy, one.expand(n, N_ENT), 1.35 * one, one, one], 1)
        lamp = torch.where(self.sw_on[:, None], self.sw_col, torch.full_like(self.sw_col, 0.12))
        col = torch.cat([self.col_col[:, None].expand(n, N_COL, 3), self.ball_col, lamp[:, None], ecol,
                         torch.where(wind[..., None], torch.tensor([1.0, 0.9, 0.3], device=dev), self.ent_col * 0.4), self.av_col], 1)
        eon = self.ent_on
        on = torch.cat([self.col_left, self.ball_on, torch.ones_like(one, dtype=torch.bool), eon, eon & ~dis, av, av, av], 1)
        emis = torch.cat([torch.ones(n, N_COL, device=dev), torch.zeros(n, N_BALL, device=dev), one,
                          torch.zeros(n, 2 * N_ENT + 3, device=dev)], 1) > 0
        zero3 = torch.zeros(n, 1, 3, device=dev)
        front = torch.cat([zero3.expand(n, N_COL + N_BALL + 1, 3), efw * (~dis)[..., None], zero3.expand(n, N_ENT, 3), zero3, fwd[:, None], zero3], 1)
        face = torch.cat([zero3.expand(n, N_COL + N_BALL + 1, 3), eface, zero3.expand(n, N_ENT, 3), zero3, self.av_col[:, 2:3], zero3], 1)
        crate_c = (self.box_lo[:, CRATE] + self.box_hi[:, CRATE]) / 2
        # shadow casters (x, z, radius, top, bottom): the body's is drawn whenever the body is (and always in first person)
        bsh = (show | (self.cam_kind == 0)).float()
        cy0 = self.box_lo[:, CRATE, 1]
        casters = torch.stack([torch.stack([x, z, 0.38 * bsh, y + BODY_H, y], -1)] +
                              [torch.stack([self.ent_pos[:, i, 0], self.ent_pos[:, i, 2], self.ent_r[:, i] * eon[:, i], self.ent_pos[:, i, 1] + 2 * self.ent_r[:, i],
                                            self.ent_pos[:, i, 1]], -1) for i in range(N_ENT)] +
                              [torch.stack([crate_c[:, 0], crate_c[:, 2], (self.box_hi[:, CRATE, 0] - self.box_lo[:, CRATE, 0]) * 0.6, self.box_hi[:, CRATE, 1], cy0], -1)] +
                              [torch.stack([self.ball_pos[:, i, 0], self.ball_pos[:, i, 2], self.ball_r[:, i] * self.ball_on[:, i], self.ball_pos[:, i, 1] + self.ball_r[:, i],
                                            self.ball_pos[:, i, 1] - self.ball_r[:, i]], -1) for i in range(N_BALL)], 1)
        return cen, rad, sy, col, on, emis, front, face, casters

    def _frames(self):
        ro, f, r, u, show = self._camera()
        sph = self._spheres(show)
        out = torch.empty(self.n, self.H * self.W, 3, device=self.dev)
        for s in range(0, self.n, self.chunk):
            sl = slice(s, s + self.chunk)
            out[sl] = self._render(sl, ro[sl], f[sl], r[sl], u[sl], [t[sl] for t in sph])
        img = self._hud(out.view(self.n, self.H, self.W, 3))
        return (img.clamp(0, 1) * 255).to(torch.uint8)

    def _slab(self, lo, hi, ro, inv):
        a0, a1 = lo - ro[:, None], hi - ro[:, None]
        tn, tf = None, None
        for i in range(3):
            t0, t1 = inv[..., i, None] * a0[:, None, :, i], inv[..., i, None] * a1[:, None, :, i]
            n_, f_ = torch.minimum(t0, t1), torch.maximum(t0, t1)
            tn, tf = (n_, f_) if tn is None else (torch.maximum(tn, n_), torch.minimum(tf, f_))
        return tn, tf

    def _render(self, sl, ro, f, r, u, sph):
        cen, rad, ssy, scol, son, sem, sfr, sface, casters = sph
        foc = self.focal[sl]
        d = r[:, None] * self.px + u[:, None] * self.py + f[:, None] * foc[:, None, None]
        d = d / d.norm(dim=-1, keepdim=True)
        dx, dy, dz = d.unbind(-1)
        ox, oy, oz = ro[:, 0:1], ro[:, 1:2], ro[:, 2:3]

        tg = torch.where((dy < -1e-6) & (oy > 0), -oy / dy.clamp(max=-1e-6), INF)
        gx, gz = ox + tg * dx, oz + tg * dz
        pl, ph, pon = self.pit_lo[sl], self.pit_hi[sl], self.pit_on[sl]
        inq = pon[:, None] & (gx[..., None] > pl[:, None, :, 0]) & (gx[..., None] < ph[:, None, :, 0]) \
            & (gz[..., None] > pl[:, None, :, 1]) & (gz[..., None] < ph[:, None, :, 1])
        through = inq.any(-1) & (tg < INF)
        cin = pon & (ox > pl[..., 0]) & (ox < ph[..., 0]) & (oz > pl[..., 1]) & (oz < ph[..., 1]) & (oy < 0)
        below = cin.any(-1, keepdim=True)
        q = torch.where(below, cin.int().argmax(-1, keepdim=True), inq.int().argmax(-1))
        qlo, qhi = pl.gather(1, q[..., None].expand(-1, -1, 2)), ph.gather(1, q[..., None].expand(-1, -1, 2))
        tx = sdiv(torch.where(dx > 0, qhi[..., 0], qlo[..., 0]) - ox, dx)
        tz = sdiv(torch.where(dz > 0, qhi[..., 1], qlo[..., 1]) - oz, dz)
        dq = self.pit_d[sl].gather(1, q)
        ty = torch.where(dy < 0, sdiv(-dq - oy, dy), torch.where(dy > 0, sdiv(-oy, dy), INF))
        txz = torch.minimum(tx, tz)
        pit_floor = ty <= txz
        tp = torch.where((through | below) & ~(pit_floor & (dy > 0)), torch.minimum(txz, ty), INF)
        tg = torch.where(through | below, INF, tg)

        inv = 1 / torch.where(d.abs() < 1e-6, torch.full_like(d, 1e-6), d)
        lo, hi = self.box_lo[sl], self.box_hi[sl]
        tn, tf = self._slab(lo, hi, ro, inv)
        tbox, kb = torch.where(self.box_on[sl][:, None] & (tn < tf) & (tn > 1e-3), tn, INF).min(-1)

        wl, wh = self.wed_lo[sl], self.wed_hi[sl]
        tn, tf = self._slab(wl, wh, ro, inv)
        tan = (wh[..., 1] - wl[..., 1]) / (wh[..., 0] - wl[..., 0]).clamp(min=1e-3)
        den = dy[..., None] - tan[:, None] * dx[..., None]
        num = (wl[..., 1] - tan * wl[..., 0] - (oy - tan * ox))[:, None]
        tpl = sdiv(num, den)
        tn2 = torch.where(den < 0, torch.maximum(tn, tpl), tn)
        tf2 = torch.where(den > 0, torch.minimum(tf, tpl), tf)
        okw = self.wed_on[sl][:, None] & (tn2 < tf2) & (tn2 > 1e-3) & ~((den.abs() < 1e-6) & (num < 0))
        twed, kw = torch.where(okw, tn2, INF).min(-1)
        wplane = ((den < 0) & (tpl >= tn)).gather(-1, kw[..., None]).squeeze(-1)

        oc = ro[:, None] - cen
        ocy = oc[..., 1] / ssy
        dyp = dy[..., None] / ssy[:, None]
        a = (dx * dx + dz * dz)[..., None] + dyp * dyp
        b = dx[..., None] * oc[:, None, :, 0] + dyp * ocy[:, None] + dz[..., None] * oc[:, None, :, 2]
        disc = b * b - a * (oc[..., 0] ** 2 + ocy ** 2 + oc[..., 2] ** 2 - rad ** 2)[:, None]
        ts = (-b - disc.clamp(min=0).sqrt()) / a
        tsph, ks = torch.where(son[:, None] & (disc > 0) & (ts > 1e-3), ts, INF).min(-1)

        tc = torch.where((dy > 1e-6) & self.indoor[sl, None], sdiv(self.ceil_h[sl, None] - oy, dy), INF)
        t, kind = torch.stack([tg, tp, tbox, twed, tsph, tc], -1).min(-1)
        p = ro[:, None] + d * t.clamp(max=200)[..., None]
        px, py, pz = p.unbind(-1)
        ew = 0.02 + 1.4 * t / (foc[:, None] * self.W)

        def g3(src, idx):
            return src.gather(1, idx[..., None].expand(-1, -1, 3))

        isw = kind == 3
        blo = torch.where(isw[..., None], g3(wl, kw), g3(lo, kb))
        bhi = torch.where(isw[..., None], g3(wh, kw), g3(hi, kb))
        dl, dh = (p - blo).abs(), (p - bhi).abs()
        ax = torch.minimum(dl, dh).argmin(-1)
        sg = torch.where(dl.gather(-1, ax[..., None]) < dh.gather(-1, ax[..., None]), -1.0, 1.0)
        bn = torch.nn.functional.one_hot(ax, 3).float() * sg
        tk = tan.gather(1, kw)
        pn = torch.stack([-tk, torch.ones_like(tk), torch.zeros_like(tk)], -1)
        slope_face = isw & wplane
        bn = torch.where(slope_face[..., None], pn / pn.norm(dim=-1, keepdim=True), bn)
        top_y = torch.where(isw, blo[..., 1] + tk * (px - blo[..., 0]), bhi[..., 1])
        i0 = torch.minimum(px - blo[..., 0], bhi[..., 0] - px)
        i1 = torch.minimum(py - blo[..., 1], top_y - py)
        i2 = torch.minimum(pz - blo[..., 2], bhi[..., 2] - pz)
        edge_b = torch.where(ax == 0, torch.minimum(i1, i2), torch.where(ax == 1, torch.minimum(i0, i2), torch.minimum(i0, i1)))
        edge_b = torch.where(slope_face, torch.minimum(i0, i2), edge_b)

        sn = p - g3(cen, ks)
        syk = ssy.gather(1, ks)
        sn = torch.stack([sn[..., 0], sn[..., 1] / syk ** 2, sn[..., 2]], -1)
        sn = sn / sn.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        fr = g3(sfr, ks)
        dotf = (sn * fr).sum(-1)
        lat = sn[..., 0] * fr[..., 2] - sn[..., 2] * fr[..., 0]
        eye = (dotf > 0.5) & (((lat.abs() - 0.32) ** 2 + (sn[..., 1] - 0.2) ** 2) < 0.012)
        spc = torch.where((dotf > 0.3)[..., None], g3(sface, ks), g3(scol, ks))
        spc = torch.where(eye[..., None], torch.full_like(spc, 0.04), spc)

        sgx = torch.where(tx <= tz, -dx.sign(), torch.zeros_like(dx))
        sgz = torch.where(tx <= tz, torch.zeros_like(dz), -dz.sign())
        up = torch.tensor([0.0, 1.0, 0.0], device=self.dev)
        pitn = torch.where(pit_floor[..., None], up, torch.stack([sgx, torch.zeros_like(dx), sgz], -1))
        nrm = torch.where((kind == 1)[..., None], pitn, torch.where(((kind == 2) | isw)[..., None], bn,
                          torch.where((kind == 4)[..., None], sn, torch.where((kind == 5)[..., None], -up, up.expand_as(p)))))
        haz = self.pit_haz[sl].gather(1, q)
        wat = self.pit_water[sl].gather(1, q)
        mat = torch.where(kind == 1, torch.where(pit_floor, torch.where(haz, HAZARD, GROUND), PITM), torch.where(kind == 2, self.box_mat[sl].gather(1, kb),
                          torch.where(isw, RAMP, torch.where(kind == 5, CEIL, GROUND))))
        sc = self.mat_sc[sl].gather(1, mat)
        uu = torch.where(nrm[..., 0].abs() > 0.5, pz, px) * sc
        vv = torch.where(nrm[..., 1].abs() > 0.5, pz, py) * sc
        tex = self._tex(uu, vv, self.mat_fam[sl].gather(1, mat), self.anim[sl, None])
        c1, c2 = g3(self.mat_c1[sl], mat), g3(self.mat_c2[sl], mat)
        col = c2 + (c1 - c2) * tex[..., None]
        # Vibrant animated blue/teal water tint for buoyant water pits
        wrip = 0.78 + 0.22 * vnoise(px * 2.2 + self.anim[sl, None] * 0.25, pz * 2.2 - self.anim[sl, None] * 0.18)
        wcol = torch.tensor([0.14, 0.46, 0.88], device=self.dev) * wrip[..., None]
        col = torch.where(((kind == 1) & wat)[..., None], wcol, col)
        # fine detail for close surfaces, each octave faded out once a pixel covers half its period
        fpix = 2 * t / (foc[:, None] * self.H)
        det = sum(a * (1 - fpix * sc * fq).clamp(0, 1) * (vnoise(uu * fq + o, vv * fq - o) - 0.5) for a, fq, o in ((0.8, 4.0, 0.0), (0.8, 13.0, 3.1), (0.8, 37.0, 7.7)))
        col = col * (1 + det)[..., None] + 0.12 * det[..., None]
        lit = (kind == 2) & (mat == SWITCHM) & self.sw_on[sl, None]
        col = torch.where(lit[..., None], self.sw_col[sl, None] * (0.8 + 0.2 * tex[..., None]), col)
        col = torch.where((kind == 4)[..., None], spc, col)

        sun = self.sun[sl][:, None]
        light = self.amb[sl, None] + self.sun_k[sl, None] * (nrm * sun).sum(-1).clamp(min=0)
        light = light * torch.where(kind == 1, torch.exp(py.clamp(max=0) * 0.45), 1.0)
        emis = ((kind == 4) & sem.gather(1, ks)) | ((kind == 1) & pit_floor & haz) | lit
        col = col * torch.where(emis, 1.0, light)[..., None]
        glow = torch.where((kind == 1) & ~pit_floor & haz, 0.8 * torch.exp(-(py + dq).clamp(min=0) * 1.3), 0.0)
        col = col + self.mat_c1[sl, HAZARD][:, None] * glow[..., None]
        pd_ =torch.hypot((pl[:, None, :, 0] - px[..., None]).clamp(min=0) + (px[..., None] - ph[:, None, :, 0]).clamp(min=0),
                          (pl[:, None, :, 1] - pz[..., None]).clamp(min=0) + (pz[..., None] - ph[:, None, :, 1]).clamp(min=0))
        lip = (kind == 0) & (torch.where(pon[:, None], pd_, INF).amin(-1) < ew)
        edge = (((kind == 2) | isw) & (edge_b < ew)) | lip | ((kind == 1) & ~pit_floor & (-py < ew))
        col = col * torch.where(edge, 0.5, 1.0)[..., None]
        cs = casters
        hgt = (cs[:, None, :, 4] - py[..., None]).clamp(min=0)  # soft blob shadows: wider and fainter the higher the caster
        rr = cs[:, None, :, 2] * (1 + 0.35 * hgt.clamp(max=3))
        d2 = ((px[..., None] - cs[:, None, :, 0]) ** 2 + (pz[..., None] - cs[:, None, :, 1]) ** 2) / (rr * rr).clamp(min=1e-6)
        shd = ((1 - d2).clamp(0, 1).sqrt() * 0.55 / (1 + 0.6 * hgt) * (py[..., None] < cs[:, None, :, 3] - 0.05)).amax(-1)
        col = col * (1 - shd * ((nrm[..., 1] > 0.5) & (kind != 4)))[..., None]

        st_, sh_ = self.sky_top[sl][:, None], self.sky_hor[sl][:, None]
        skyc = sh_ + (st_ - sh_) * dy.clamp(min=0)[..., None] ** 0.6
        cl_ = vnoise(sdiv(dx, dy.clamp(min=0.05)) * 2 + self.anim[sl, None] * 0.01, sdiv(dz, dy.clamp(min=0.05)) * 2)
        skyc = skyc + (1 - skyc) * ((cl_ - 0.55).clamp(min=0) * 2.2 * self.clouds[sl, None] * (dy > 0.02))[..., None]
        skyc = torch.where(((d * sun).sum(-1) > 0.996)[..., None], torch.full_like(skyc, 1.0), skyc)
        fog = (1 - torch.exp(-t.clamp(max=200) * self.fog_k[sl, None]))[..., None]
        col = col * (1 - fog) + self.fog_col[sl][:, None] * fog
        # Underwater blue tint when immersed in buoyant water
        sub = (self.in_water[sl] & (ro[:, 1] < 0.4))[:, None, None]
        out_c = torch.where((t >= INF)[..., None], skyc, col)
        return torch.where(sub, out_c * 0.68 + torch.tensor([0.05, 0.22, 0.42], device=self.dev) * 0.32, out_c)

    def _tex(self, u, v, fam, k):
        fu, fv = u.floor(), v.floor()
        cell = hsh(fu, fv)
        row = (v * 2).floor()
        bu = u + 0.5 * (row % 2)
        pu = (u * 2).floor()
        plank = torch.where(u * 2 - pu < 0.08, 0.05, (0.55 + 0.35 * hsh(pu, pu * 0.37)) * (0.85 + 0.15 * (v * 7 + pu * 3).sin()))
        return torch.stack([
            ((fu + fv) % 2) * 0.75 + 0.25 * cell,
            torch.where((bu - bu.floor() < 0.07) | (v * 2 - row < 0.12), 0.0, 0.65 + 0.35 * hsh(bu.floor(), row)),
            plank,
            0.65 * vnoise(u, v) + 0.35 * vnoise(u * 3.1 + 7.7, v * 3.1),
            torch.where((u - fu < 0.06) | (v - fv < 0.06), 0.0, 0.6 + 0.4 * cell),
            0.5 + 0.5 * (u * 3 + 2 * (v * 2).sin()).sin(),
            torch.where(((u * 2.5) % 1 < 0.35) | ((v * 1.2) % 1 < 0.1), 1.0, 0.15),
            torch.where(((u % 1) - (v % 1)).abs() < 0.1, 0.2, plank),
            ((torch.hypot(u % 1 - 0.5, v % 1 - 0.5) * 12).floor() % 2),
            vnoise(u * 1.5 + k * 0.35, v * 1.5 - k * 0.2)], -1).gather(-1, fam[..., None]).squeeze(-1)

    def _hud(self, img):
        X = ((torch.arange(self.W, device=self.dev) + 0.5) / self.W)[None, None, :]
        Y = ((torch.arange(self.H, device=self.dev) + 0.5) / self.H)[:, None][None]
        sc = self.hud_sc[:, None, None]
        right, bottom = (self.hud_corner % 2 == 1)[:, None, None], (self.hud_corner >= 2)[:, None, None]
        bw, bh = 0.3 * sc, 0.05 * sc
        x0 = torch.where(right, 1 - 0.04 - bw, 0.04)
        y0 = torch.where(bottom, 1 - 0.04 - bh, 0.04)
        inb = (X >= x0) & (X < x0 + bw) & (Y >= y0) & (Y < y0 + bh)
        rel = (X - x0) / bw
        nseg = self.hud_seg[:, None, None]
        lit = (rel < self.health.clamp(0, 1)[:, None, None]) & ~((nseg > 1) & ((rel * nseg) % 1 < 0.1))
        img = torch.where(inb[..., None], torch.where(lit[..., None], self.hud_col[:, None, None], torch.full_like(img, 0.12)), img)
        ps = 0.045 * sc
        py0 = torch.where(bottom, y0 - 1.4 * ps, y0 + bh + 0.4 * ps)
        k = torch.arange(7, device=self.dev)[None, :, None, None]
        cx = torch.where(right[:, None], (x0 + bw)[:, None] - (k + 0.5) * 1.35 * ps[:, None], x0[:, None] + (k + 0.5) * 1.35 * ps[:, None])
        pip = (((X - cx).abs() < ps[:, None] / 2) & ((Y - py0[:, None] - ps[:, None] / 2).abs() < ps[:, None] / 2) & (k < self.collected.view(-1, 1, 1, 1))).any(1)
        ly = torch.where(bottom, py0 - 1.4 * ps, py0 + 1.4 * ps) + ps / 2  # lives: diamonds in the body's colour
        life = (((X - cx).abs() + (Y - ly[:, None]).abs() < 0.6 * ps[:, None]) & (k < self.lives_left.view(-1, 1, 1, 1))).any(1)
        img = torch.where(pip[..., None], self.col_col[:, None, None], torch.where(life[..., None], self.av_col[:, 0, None, None], img))
        img = torch.where((self.hurt_t > 0)[:, None, None, None], img * 0.45 + self.flash_col[:, None, None] * 0.55, img)
        img = img * torch.where(self.fade_t > 0, (self.fade_t - FADE).abs().float() / FADE, 1.0)[:, None, None, None]
        cx, cy = (X - 0.5).abs(), (Y - 0.5).abs()
        icon = (cx > 0.025) & (cx < 0.075) & (cy < 0.11)
        frame = self.pause_box[:, None, None] & (cx < 0.3) & (cy < 0.22) & ~((cx < 0.285) & (cy < 0.205))
        dim = torch.where((icon | frame)[..., None], self.pause_col[:, None, None], img * 0.35)
        # Universal dialog / cutscene text-box overlay (cleared by Jump or Interact)
        dy0 = torch.where(self.dialog_top[:, None, None], 0.08, 0.66)
        in_d = (X >= 0.08) & (X <= 0.92) & (Y >= dy0) & (Y <= dy0 + 0.24)
        brd_d = in_d & ((X < 0.10) | (X > 0.90) | (Y < dy0 + 0.02) | (Y > dy0 + 0.22))
        line1 = (X >= 0.14) & (X <= 0.80) & ((Y - (dy0 + 0.06)).abs() < 0.012)
        line2 = (X >= 0.14) & (X <= 0.72) & ((Y - (dy0 + 0.12)).abs() < 0.012)
        line3 = (X >= 0.14) & (X <= 0.56) & ((Y - (dy0 + 0.18)).abs() < 0.012)
        dlg_c = torch.where(brd_d[..., None], torch.full_like(img, 0.92),
                            torch.where((line1 | line2 | line3)[..., None], torch.full_like(img, 0.95), img * 0.22 + 0.05))
        img = torch.where(((self.dialog_left > 0)[:, None, None] & in_d)[..., None], dlg_c, img)
        return torch.where(self.paused[:, None, None, None], dim, img)
