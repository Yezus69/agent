import math

import torch

from couch.adapter.base import CELLS, STICK, stick_dir
from couch.sim.proc3d_render import Render, slab, wrap
from couch.sim.proc3d_world import (BODY_H, BODY_R, CAM_L, CAM_R, CON, CRATE, DASH, DISABLED, DT, EVENTS, FADE, FUNCS, GATE, GROUND, INF,  # noqa: F401
                                    INTERACT, JUMP, LUNGE, N_BALL, N_BOX, N_COL, N_CON, N_ENT, N_LOOK, N_MOB, N_MOV, N_TRIAL, N_WED, NAMES,
                                    PATROL, PAUSE, PLATM, RECOVER, STRAFE_L, STRAFE_R, SW, SWITCHM, WALL, WIND, Draws, _h32, FENCE, GLASS,
                                    default_params, generate)

GX, GZ = 48, 16  # the chaser's route grid over the arena


class Proc3DEnv(Render):
    # sampler: None (params uniform over the box, drawn from each world's seed) | tensor (d,) or (B, d) | callable(world indices)
    # returning params (len, d) or (params, seeds). episode_len (int or (lo, hi)) overrides the ep_len parameter when given.
    # world_fn(params, seeds, n_buttons, device) builds worlds (default generate); evaluation scenes pass their own.
    def __init__(self, n_envs=64, hw=(112, 112), device="cuda", n_buttons=9, episode_len=None, seed=0, chunk=64, sampler=None, world_fn=None):
        assert n_buttons >= len(FUNCS)
        self.n, self.H, self.W, self.nb, self.chunk = int(n_envs), int(hw[0]), int(hw[1]), int(n_buttons), int(chunk)
        self.dev = torch.device(device)
        self.ep_range = (episode_len, episode_len) if isinstance(episode_len, int) else episode_len
        self.seed, self.sampler = int(seed), sampler.to(self.dev) if torch.is_tensor(sampler) else sampler
        self.world_fn = world_fn or generate
        self.stick = torch.tensor([[ux * r / 2, uy * r / 2] for ux, uy, r in map(stick_dir, range(CELLS))], device=self.dev)
        ys = 1 - (torch.arange(self.H, device=self.dev) + 0.5) / self.H * 2
        xs = ((torch.arange(self.W, device=self.dev) + 0.5) / self.W * 2 - 1) * (self.W / self.H)
        self.px = xs[None, :].expand(self.H, -1).reshape(1, -1, 1)
        self.py = ys[:, None].expand(-1, self.W).reshape(1, -1, 1)
        self.sw_ids = torch.tensor(SW, device=self.dev)
        self.plate_of = torch.zeros(N_BOX, dtype=torch.long, device=self.dev)
        self.plate_of[self.sw_ids] = torch.arange(len(SW), device=self.dev)
        n, dev = self.n, self.dev

        def z(*s, dt=torch.float32):
            return torch.zeros((n, *s), dtype=dt, device=dev)

        self.pos, self.vel, self.safe_pos = z(3), z(3), z(3)
        self.yaw, self.cam_yaw, self.slope, self.health, self.crate_vy = z(), z(), z(), z(), z()
        self.yaw_rate, self.jump_y0, self.air_top, self.gait = z(), z(), z(), z()
        self.grounded, self.paused, self.sw_on, self.rising = z(dt=torch.bool), z(dt=torch.bool), z(dt=torch.bool), z(dt=torch.bool)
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
        # nursery and game-layer state
        self.la_pos, self.la_vel, self.la_yaw, self.la_jb = z(N_LOOK, 3), z(N_LOOK, 3), z(N_LOOK), z(N_LOOK, dt=torch.bool)
        self.mob_phase, self.mob_level, self.mob_drive = z(N_MOB), z(N_MOB), z(N_MOB)
        self.mov_pos = z(N_MOV, 3)
        self.con_open, self.con_first = z(N_CON, dt=torch.bool), z(dt=torch.long)
        self.plate_lit, self.plate_t = z(len(SW), dt=torch.bool), z(len(SW), dt=torch.long)
        self.title_on, self.dlg_on, self.dlg_t, self.dlg_id = z(dt=torch.bool), z(dt=torch.bool), z(dt=torch.long), z(dt=torch.long)
        self.tt, self.trial_k, self.spinning = z(dt=torch.long), z(dt=torch.long), z(dt=torch.bool)
        self.flow = torch.full((n, GZ, GX), INF, device=dev)
        self.TL, self.gk = 256, 0  # every world's recent pads, for things driven by other worlds
        self.ring = torch.zeros(self.TL, n, 1 + self.nb, dtype=torch.long, device=dev)
        self.ring[..., 0] = STICK["center"]
        self.spec_keys, self.nbx, self.has = [], N_BOX, {}

    # ---------------------------------------------------------------- learner API: pixels only
    @torch.no_grad()
    def reset(self, params=None, seeds=None):
        self._new_worlds(torch.arange(self.n, device=self.dev), params, seeds)
        return self._frames(), torch.ones(self.n, dtype=torch.bool, device=self.dev)

    @torch.no_grad()
    def step(self, pad):
        pad = torch.as_tensor(pad, device=self.dev).long()
        self.ring[self.gk % self.TL] = pad
        self.gk += 1
        self.pads = torch.cat([pad[:, None], self.pads[:, :-1]], 1)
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
                 collected=self.collected, held=self.held, paused=self.paused, fade=self.fade_t, invuln=self.invuln,
                 sw_on=self.sw_on, gate_top=self.box_hi[:, GATE, 1], gate_on=self.box_on[:, GATE], crate_lo=self.box_lo[:, CRATE],
                 crate_hi=self.box_hi[:, CRATE], ball_pos=self.ball_pos, ball_vel=self.ball_vel, col_left=self.col_left,
                 ent_pos=self.ent_pos, ent_yaw=self.ent_yaw, ent_state=self.ent_state, slope=self.slope, support=self.sup,
                 room=(self.pos[:, 0:1] > self.room_x1[:, :2]).sum(1), ego_fwd_lat_dy_dyaw=self.ego, blocked=self.blocked,
                 safe_pos=self.safe_pos, lives_left=self.lives_left, params=self.params, seed=self.seed_w,
                 la_pos=self.la_pos, la_yaw=self.la_yaw, mob_drive=self.mob_drive, mob_level=self.mob_level, mov_pos=self.mov_pos,
                 con_open=self.con_open, con_first=self.con_first, plate_lit=self.plate_lit, title_on=self.title_on, dlg_on=self.dlg_on,
                 trial_k=self.trial_k, trial_t=self.tt, spinning=self.spinning, box_on=self.box_on)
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
        w = self.world_fn(params, seeds, self.nb, self.dev)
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
        self.la_pos[ii] = self.la_pos0[ii]
        self.la_yaw[ii] = self.la_yaw0[ii]
        self.mov_pos[ii] = self.mov_a[ii]
        self.title_on[ii] = self.title[ii]
        self.con_first[ii] = -1
        for t in (self.vel, self.slope, self.crate_vy, self.paused, self.sw_on, self.sup, self.invuln, self.hurt_t,
                  self.fade_t, self.fade_kind, self.stun, self.collected, self.prev_btn, self.ball_vel, self.ent_state,
                  self.ent_t, self.ent_dir, self.yaw_rate, self.jump_y0, self.air_top, self.rising, self.pads, self.over, self.ep_t,
                  self.la_vel, self.la_jb, self.mob_phase, self.mob_level, self.mob_drive, self.con_open, self.plate_lit, self.plate_t,
                  self.dlg_on, self.dlg_t, self.dlg_id, self.tt, self.trial_k, self.spinning, *self.ev.values()):
            t[ii] = 0
        self.flow[ii] = INF
        self.pads[ii, :, 0] = STICK["center"]  # the latency queue starts with a neutral pad
        for k in EVENTS:
            self.prev_counts[k][ii] = self.counts[k][ii]
            self.counts[k][ii] = 0
        self.slot_ep[ii] += 1
        self.refresh()

    def refresh(self):
        # batch-level switches: work for content no world in the batch has is skipped (call again after editing a world by hand)
        see = ((self.box_mat == FENCE) | (self.box_mat == GLASS)) & self.box_on
        flags = torch.stack([self.la_on.any(), self.mob_on.any(), self.mov_on.any(), see.any(), self.path_on.any(),
                             (self.title | (self.dlg_rate > 0)).any(), self.ent_chase.any(), (self.trial_len > 0).any(), self.con_has.any(),
                             (self.cam_kind == 3).any(), (self.ent_on & (self.ent_cue == 2)[:, None]).any()]).tolist()
        self.has = dict(zip(("look", "mob", "mov", "see", "path", "ui", "chase", "trial", "con", "fixed", "ring"), flags))
        used = (self.box_on | torch.cat([torch.zeros_like(self.box_on[:, :CON]), self.con_has, torch.zeros_like(self.box_on[:, CON + N_CON:])], 1)).any(0)
        self.nbx = max(19, int((used.long() * torch.arange(1, N_BOX + 1, device=self.dev)).max()))

    def boxes(self):
        return self.box_lo[:, :self.nbx], self.box_hi[:, :self.nbx], self.box_on[:, :self.nbx]

    def _u(self, x):
        # a per-world uniform number for any integer tensor x (leading dim = worlds)
        k = self.wkey.view(-1, *([1] * (x.dim() - 1)))
        return torch.bitwise_right_shift(_h32(k ^ _h32(x)), 8).float() / 16777216.0

    def _others_pad(self, lag, hold, k0):
        # pads for things moved by other worlds: another world's pad lag ticks ago (own pad when alone), or a seeded babble
        # (holds of hold ticks) in test scenes, so that a scene does not depend on its batch or on the policy being tested
        n, J = lag.shape
        j = torch.arange(J, device=self.dev)
        src = (torch.arange(n, device=self.dev)[:, None] + 1 + j + k0) % n
        rp = self.ring.view(-1, 1 + self.nb)[((self.gk - 1 - lag) % self.TL) * n + src]
        h = (self.ep_t[:, None] + j * 977) // hold.clamp(min=1)
        c = (h * 64 + (j + k0) * 8)[..., None] + torch.arange(1 + self.nb, device=self.dev)
        u = self._u(c)
        bab = torch.cat([(u[..., :1] * CELLS).long().clamp(max=CELLS - 1), (u[..., 1:] < 0.3).long()], -1)
        return torch.where(self.la_babble[:, None, None], bab, rp)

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
        bl, bh, bo = self.boxes()
        lo, hi = bl[:, None], bh[:, None]
        xe, ze, ye = x[..., None], z[..., None], yref[..., None]
        step = self.step_h.view(-1, *([1] * x.dim())) if step is None else step[..., None]
        k = torch.arange(self.nbx, device=self.dev)
        inb = bo[:, None] & (xe >= lo[..., 0]) & (xe <= hi[..., 0]) & (ze >= lo[..., 2]) & (ze <= hi[..., 2]) & (k != skip)
        hb = torch.where(inb & (hi[..., 1] <= ye + step), hi[..., 1], -INF)
        hw, inw, tan = self._wedge_h(x, z)
        follow = (prev_sup[..., None] == 1 + N_BOX + torch.arange(N_WED, device=self.dev)) if prev_sup is not None else False
        hw = torch.where(inw & ((hw <= ye + step) | follow), hw, -INF)
        pl, ph = self.pit_lo[:, None], self.pit_hi[:, None]
        inp = self.pit_on[:, None] & (xe > pl[..., 0]) & (xe < ph[..., 0]) & (ze > pl[..., 1]) & (ze < ph[..., 1])
        base = torch.where(inp, -self.pit_d[:, None], torch.zeros_like(xe)).amin(-1)
        h, kind = torch.cat([base[..., None], hb, hw], -1).max(-1)
        kind = torch.where(kind > self.nbx, kind + (N_BOX - self.nbx), kind)  # wedge ids do not depend on how many boxes are live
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
        bl, bh, bo = self.boxes()
        lo, hi = bl[:, None], bh[:, None]
        xe, ze = x[..., None], z[..., None]
        blk = bo[:, None] & (hi[..., 1] > (yb + step)[..., None]) & (lo[..., 1] < head[..., None])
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
        BL, BH, BO = self.boxes()
        bl, bh, rr = BL[:, None, :, ::2], BH[:, None, :, ::2], r[..., None, None]
        ex, ez = self.stick.new_tensor([1.0, 0.0]), self.stick.new_tensor([0.0, 1.0])
        lo, hi = torch.cat([bl - rr * ex, bl - rr * ez], -2), torch.cat([bh + rr * ex, bh + rr * ez], -2)
        blk = BO[:, None] & (BH[:, None, :, 1] > (yb + step)[..., None]) & (BL[:, None, :, 1] < head[..., None])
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
        edge = btn & ~self.prev_btn
        press = edge.gather(1, self.btn_fn) & self.fn_on  # a switched-off ability leaves its buttons dead
        held = (btn.gather(1, self.btn_fn) & self.fn_on).float()
        self.prev_btn = btn
        # a title screen or a dialog waits for its own secret button; nothing else acts meanwhile
        tgo = self.title_on & edge.gather(1, self.title_btn[:, None]).squeeze(1)
        dgo = self.dlg_on & (self.dlg_t >= 2) & edge.gather(1, self.dlg_btn[:, None]).squeeze(1)
        self.title_on, self.dlg_on = self.title_on & ~tgo, self.dlg_on & ~dgo
        ev["title"], ev["dialog"] = tgo, dgo
        wait = self.title_on | self.dlg_on
        press, held = press & ~wait[:, None], held * ~wait[:, None]
        self.paused ^= press[:, PAUSE]
        ev["pause"] = press[:, PAUSE]
        live = ~self.paused & ~wait
        ctl = live & (self.fade_t == 0) & ~self.spinning
        stun = self.stun > 0
        dtw, dta = DT * live.float(), DT * ctl.float()
        cf = (ctl & ~stun).float()
        g = self.grav
        lo, hi, bon = self.boxes()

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
        self.yaw = self.yaw + self.yaw_rate * ctl + 0.55 * (self.spinning & live)  # being spun turns the body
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
        speed = self.move_v * (1 + (self.dash_mul - 1) * held[:, DASH] * cf)
        steep = g0 & (self.slope > self.traction)
        tau = torch.where(g0, torch.where(moving, self.tau_acc, self.tau_stop), self.tau_acc * 3)
        tau = torch.where(steep | stun, torch.full_like(tau, 0.6), tau)
        ctrl_k = torch.where(steep, 0.15, 1.0)
        blend = 1 - torch.exp(-dta / tau)
        vx = vx + (mx * speed * ctrl_k - vx) * blend - torch.where(steep, g * self.slope.sin() * dta, 0.0)
        vz = vz + (mz * speed * ctrl_k - vz) * blend
        vmag = torch.hypot(vx, vz)
        vx, vz = vx * (11.0 / vmag.clamp(min=11.0)), vz * (11.0 / vmag.clamp(min=11.0))
        jump = press[:, JUMP] & g0 & ~steep & ctl & ~stun  # no push-off from a slope past the traction limit
        ev["jump"] = jump
        vy = torch.where(jump, self.jump_v, vy)
        self.jump_y0 = torch.where(jump, self.pos[:, 1], self.jump_y0)
        self.rising = (self.rising | jump) & (vy > 0)
        # releasing the button cuts the rise, so the apex stays at the tap height (jump_tap x jump_h)
        cut = self.rising & ctl & ~jump & (held[:, JUMP] < 0.5)
        vcap = (2 * g * (self.jump_tap * self.jump_h - (self.pos[:, 1] - self.jump_y0)).clamp(min=0)).sqrt()
        vy = torch.where(cut, torch.minimum(vy, vcap), vy)
        air = ~g0 | jump
        vy_end = torch.where(air, vy - g * dta, torch.zeros_like(vy))
        x0, y0, z0 = self.pos.unbind(-1)
        y1 = y0 + 0.5 * (vy + vy_end) * dta  # exact for constant gravity, so the apex is jump_h
        yb = torch.maximum(y0, y1)
        step = torch.where(g0 & ~jump, self.step_h, 0.0) + 1e-3  # only a body standing on ground steps up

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
        half = (ch - cl)[:, None, ::2] / 2
        tn, tf, _a = slab(((cl + ch) / 2)[:, None, ::2], d3[:, None, ::2], lo[..., ::2] - half, hi[..., ::2] + half)
        others = torch.arange(self.nbx, device=dev) != CRATE
        hit = bon & others & (hi[..., 1] > cl[:, None, 1] + self.step_h[:, None]) & (lo[..., 1] < ch[:, None, 1]) \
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
            nx, nz = (t[:, 0] for t in self._sweep(x[:, None], z[:, None], ddx[:, None], ddz[:, None], yb[:, None], rb[:, None], step[:, None], head)[:2])
            nx = torch.where(deep, torch.minimum(torch.maximum(nx, qlo[..., 0]), qhi[..., 0]), nx)
            nz = torch.where(deep, torch.minimum(torch.maximum(nz, qlo[..., 1]), qhi[..., 1]), nz)
            pl, ph = self.pit_lo, self.pit_hi
            over = (self.pit_on & (nx[:, None] > pl[..., 0]) & (nx[:, None] < ph[..., 0]) & (nz[:, None] > pl[..., 1]) & (nz[:, None] < ph[..., 1])
                    & (self.pit_d > self.step_h[:, None])).any(1)
            cover = (bon & (nx[:, None] >= lo[..., 0]) & (nx[:, None] <= hi[..., 0]) & (nz[:, None] >= lo[..., 2]) & (nz[:, None] <= hi[..., 2])
                     & ((hi[..., 1] - y0[:, None]).abs() <= self.step_h[:, None])).any(1)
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
        inb = bon & (x[:, None] >= lo[..., 0]) & (x[:, None] <= hi[..., 0]) & (z[:, None] >= lo[..., 2]) & (z[:, None] <= hi[..., 2])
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

        # camera (a fixed room camera's yaw is its view's, so camera-relative control means relative to that view)
        spd = torch.hypot(self.vel[:, 0], self.vel[:, 2])
        stepped = (press[:, CAM_R].float() - press[:, CAM_L].float()) * self.cam_step * cf
        cy = cy_ + torch.where(self.cam_step > 0, stepped, turn * self.turn_fast)
        cy = cy + torch.where((self.cam_kind == 1) & (spd > 0.5), self.follow * wrap(self.yaw - cy), 0.0) * ctl.float()
        if self.has["fixed"]:
            fc, fl = self.fixed_view()
            cy = torch.where(self.cam_kind == 3, torch.atan2(fl[:, 0] - fc[:, 0], fl[:, 2] - fc[:, 2]), cy)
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

        # entities: patrol -> pursue -> wind up (facing locked) -> lunge -> recover; a chaser follows its route grid to the body
        # and tags it; each is disabled only through its world's weak side
        ep, eyaw, st, et = self.ent_pos, self.ent_yaw, self.ent_state, self.ent_t
        chase = self.ent_chase
        act = self.ent_on & (st != DISABLED) & live[:, None]
        tx, tz = x[:, None] - ep[..., 0], z[:, None] - ep[..., 2]
        dist = torch.hypot(tx, tz)
        efx0, efz0 = eyaw.sin(), eyaw.cos()
        seen = (tx * efx0 + tz * efz0) >= self.ent_cos * dist  # a guard sees only outside its blind sector
        hl, hh = self.ent_home_lo, self.ent_home_hi
        home = (x[:, None] > hl[..., 0] - 1) & (x[:, None] < hh[..., 0] + 1) & (z[:, None] > hl[..., 1] - 1) & (z[:, None] < hh[..., 1] + 1)
        aware = act & home & (y[:, None].abs() < 1.0) & (dist < self.ent_sight) & (self.fade_t == 0)[:, None] & seen & ~chase
        r2 = (torch.bitwise_right_shift(_h32(self.wkey[:, None] ^ _h32(self.ep_t[:, None] * 4 + torch.arange(4, device=dev))), 8).float()
              / 16777216.0).view(n, N_ENT, 2)
        wpd = torch.hypot(self.ent_wp[..., 0] - ep[..., 0], self.ent_wp[..., 1] - ep[..., 2])
        self.ent_wp = torch.where(((wpd < 0.5) & live[:, None])[..., None], hl + r2 * (hh - hl), self.ent_wp)
        idle = self.ent_post & ~aware  # a sentry on post holds its heading until it sees the body
        tang = torch.where(aware, torch.atan2(tx, tz), torch.where(idle, self.ent_yaw0, torch.atan2(self.ent_wp[..., 0] - ep[..., 0], self.ent_wp[..., 1] - ep[..., 2])))
        if self.has["chase"]:
            tang = torch.where(chase, self._route(ep, x, z), tang)
        dang = wrap(tang - eyaw)
        patrol = act & (st == PATROL)
        elim = torch.where(chase, 4.0, 2.5) * dtw[:, None]
        eyaw = torch.where(patrol, wrap(eyaw + torch.maximum(torch.minimum(dang, elim), -elim)), eyaw)
        efx, efz = eyaw.sin(), eyaw.cos()
        step_e = torch.where(patrol & ~idle & (dang.abs() < torch.where(chase, 1.6, 1.0)), self.ent_v, torch.where(act & (st == LUNGE), self.ent_lv, 0.0)) * dtw[:, None]
        nex = torch.where(chase, ep[..., 0] + efx * step_e, torch.maximum(torch.minimum(ep[..., 0] + efx * step_e, hh[..., 0]), hl[..., 0]))
        nez = torch.where(chase, ep[..., 2] + efz * step_e, torch.maximum(torch.minimum(ep[..., 2] + efz * step_e, hh[..., 1]), hl[..., 1]))
        clipped = ((nex - ep[..., 0] - efx * step_e).abs() + (nez - ep[..., 2] - efz * step_e).abs()) > 1e-4
        if self.has["chase"]:  # guards stay in home zones clear of walls; a chaser goes anywhere, so it is swept against the boxes
            er = self.ent_r
            nex, nez, ehit = self._sweep(ep[..., 0], ep[..., 2], nex - ep[..., 0], nez - ep[..., 2], ep[..., 1], er, self.step_h[:, None].expand_as(er), 2 * er)[:3]
            nex, nez = self._inside(nex, nez, er)
            clipped = clipped | ehit
        ntx, ntz = x[:, None] - nex, z[:, None] - nez
        hit_e = act & (st == LUNGE) & (torch.hypot(ntx, ntz) < self.ent_r + BODY_R + 0.15) & ((ntx * efx + ntz * efz) > -0.2 * self.ent_r) \
            & (y[:, None].abs() < 1.2) & ctl[:, None]
        tag = act & chase & (st == PATROL) & (torch.hypot(ntx, ntz) < self.ent_r + BODY_R + 0.12) & (y[:, None].abs() < 1.2) & ctl[:, None]
        ev["tag"] = tag.any(1)
        et = et - live[:, None].long()
        start = patrol & aware & (dist < self.ent_range) & (wrap(torch.atan2(tx, tz) - eyaw).abs() < 0.35)
        st = torch.where(start, WIND, st)
        et = torch.where(start, self.ent_tw, et)
        go = act & (st == WIND) & (et <= 0)
        st, et = torch.where(go, LUNGE, st), torch.where(go, self.ent_tl, et)
        stop = act & (((st == LUNGE) & ((et <= 0) | clipped) & ~go) | tag)
        st, et = torch.where(stop, RECOVER, st), torch.where(stop, self.ent_tr, et)
        back = act & (st == RECOVER) & (et <= 0)
        st = torch.where(back, PATROL, st)
        along = (tx * efx + tz * efz) / dist.clamp(min=1e-4)  # +1 in front of the entity, -1 behind it
        facing = -(tx * fx[:, None] + tz * fz[:, None]) > 0.5 * dist
        weak = self.ent_weak
        side_ok = torch.where(weak == 0, along < -0.3, torch.where(weak == 1, along.abs() < 0.5, torch.zeros_like(along, dtype=torch.bool)))
        dis = (ia & ~grab & ~holding)[:, None] & act & (dist < self.ent_r + BODY_R + 0.7) & side_ok & facing & (y[:, None].abs() < 1.2)
        top_e = ep[..., 1] + 2 * self.ent_r  # landing on it from above
        stomp = act & (weak == 2) & (torch.hypot(ntx, ntz) < self.ent_r + 0.2) & (y0[:, None] >= top_e - 0.15) & (y[:, None] <= top_e + 0.35) \
            & (self.vel[:, None, 1] <= 0) & ~g0[:, None]
        self.vel = torch.where(stomp.any(1)[:, None], self.vel * torch.tensor([1.0, 0.0, 1.0], device=dev) + torch.stack(
            [torch.zeros_like(y), 0.7 * self.jump_v, torch.zeros_like(y)], -1), self.vel)
        bfree = (self.ball_on & ~hold)[..., None] & (self.ball_vel.norm(dim=-1) > 3.0)[..., None]
        ec = (ep + torch.stack([torch.zeros_like(efx), self.ent_r, torch.zeros_like(efx)], -1))[:, None]
        seg = (self.ball_pos - b_prev)[:, :, None]
        tq = (((ec - b_prev[:, :, None]) * seg).sum(-1) / (seg * seg).sum(-1).clamp(min=1e-9)).clamp(0, 1)
        bdist = (b_prev[:, :, None] + seg * tq[..., None] - ec).norm(dim=-1)
        bhit = bfree & act[:, None] & (bdist < self.ball_r[..., None] + self.ent_r[:, None])
        self.ball_vel = torch.where(bhit.any(2)[..., None], -0.3 * self.ball_vel, self.ball_vel)
        dis = dis | stomp | (bhit.any(1) & ((weak == 0) | (weak == 3)))
        st = torch.where(dis, DISABLED, st)
        ev["disable"] = dis.any(1)
        self.ent_pos = torch.stack([nex, ep[..., 1], nez], -1)
        self.ent_yaw, self.ent_state, self.ent_t = eyaw, st, et

        # switch plates latch on anything resting on them (or stay lit a while, for the timed rule); the world's rule decides
        # whether the gate sinks into the floor or rises again
        pl_, ph_ = self.box_lo[:, self.sw_ids], self.box_hi[:, self.sw_ids]

        def on_plate(px, pz, pyb):
            return (px[:, None] > pl_[..., 0, None]) & (px[:, None] < ph_[..., 0, None]) & (pz[:, None] > pl_[..., 2, None]) \
                & (pz[:, None] < ph_[..., 2, None]) & (pyb[:, None] < 0.3)

        cl, ch = self.box_lo[:, CRATE], self.box_hi[:, CRATE]
        has = torch.arange(len(SW), device=dev) < self.n_sw[:, None]
        pressed = (on_plate(x[:, None], z[:, None], y[:, None])[..., 0] & self.grounded[:, None]) \
            | (on_plate(((cl[:, 0] + ch[:, 0]) / 2)[:, None], ((cl[:, 2] + ch[:, 2]) / 2)[:, None], cl[:, 1:2])[..., 0] & self.box_on[:, CRATE, None]) \
            | (on_plate(self.ball_pos[..., 0], self.ball_pos[..., 2], self.ball_pos[..., 1] - self.ball_r) & self.ball_on[:, None]).any(2)
        pressed = pressed & live[:, None] & has
        timed = (self.sw_rule == 3)[:, None]
        ev["switch"] = (pressed & ~self.plate_lit).any(1)
        self.plate_t = torch.where(pressed, self.sw_hold[:, None], (self.plate_t - live[:, None].long()).clamp(min=0))
        self.plate_lit = torch.where(timed, self.plate_t > 0, self.plate_lit | pressed) & has
        lit = self.plate_lit
        rule = self.sw_rule
        opened = torch.where(rule == 0, lit.gather(1, self.sw_cause[:, None])[:, 0], torch.where(rule == 1, lit.any(1), (lit | ~has).all(1)))
        self.sw_on = opened | (self.tt >= self.gate_open_t)
        self.box_hi[:, self.sw_ids, 1] = torch.where(lit, 0.04, 0.12)
        gl, gh_ = self.box_lo[:, GATE], self.box_hi[:, GATE]
        under = (x > gl[:, 0] - BODY_R) & (x < gh_[:, 0] + BODY_R) & (z > gl[:, 2] - BODY_R) & (z < gh_[:, 2] + BODY_R)  # it never closes on a body
        gt = (gh_[:, 1] + torch.where(self.sw_on, -1.0, torch.where(under, 0.0, 1.0)) * self.gate_full / self.gate_t * dtw).clamp(min=0)
        gt = torch.minimum(gt, self.gate_full)
        self.box_hi[:, GATE, 1] = gt
        self.box_on[:, GATE] = self.gate_has & (gt > 0.02)

        if self.has["con"]:  # containers sink into the floor once touched, showing what is inside
            cl, ch = self.box_lo[:, CON:CON + N_CON], self.box_hi[:, CON:CON + N_CON]
            qx = torch.minimum(torch.maximum(x[:, None], cl[..., 0]), ch[..., 0])
            qz = torch.minimum(torch.maximum(z[:, None], cl[..., 2]), ch[..., 2])
            touch = self.box_on[:, CON:CON + N_CON] & (torch.hypot(x[:, None] - qx, z[:, None] - qz) < BODY_R + 0.08) & (ch[..., 1] > y[:, None] + 0.1) & ctl[:, None]
            new = touch & ~self.con_open
            ev["open"] = new.any(1)
            self.con_first = torch.where((self.con_first < 0) & new.any(1), new.int().argmax(1), self.con_first)
            self.con_open = self.con_open | new
            top_c = torch.where(self.con_open, (ch[..., 1] - self.con_full / 0.6 * dtw[:, None]).clamp(min=0), ch[..., 1])
            self.box_hi[:, CON:CON + N_CON, 1] = top_c
            self.box_on[:, CON:CON + N_CON] = self.con_has & (top_c > 0.02)

        # collectibles
        cp = self.col_pos
        got = self.col_left & ctl[:, None] & (torch.hypot(cp[..., 0] - x[:, None], cp[..., 2] - z[:, None]) < BODY_R + 0.35) \
            & (cp[..., 1] > y[:, None] - 0.3) & (cp[..., 1] < y[:, None] + BODY_H + 0.3)
        self.col_left = self.col_left & ~got
        self.collected = self.collected + got.sum(1)
        ev["pickup"] = got.any(1)

        # damage, falls, death, fade and respawn in the same world
        hurt = (hit_e | tag).any(1) & (self.invuln == 0)
        hi_e = (hit_e | tag).int().argmax(1)
        kdir = torch.where(chase, torch.atan2(ntx, ntz), eyaw).gather(1, hi_e[:, None]).squeeze(1)
        kb = torch.where(chase, self.ent_v, self.ent_lv).gather(1, hi_e[:, None]).squeeze(1).clamp(min=3.0, max=10.0) * 0.8
        self.vel = torch.where(hurt[:, None], torch.stack([kdir.sin() * kb, 0.4 * kb, kdir.cos() * kb], -1), self.vel)
        self.grounded = self.grounded & ~hurt
        inp = self.pit_on & (self.pos[:, None, 0] > self.pit_lo[..., 0]) & (self.pos[:, None, 0] < self.pit_hi[..., 0]) \
            & (self.pos[:, None, 2] > self.pit_lo[..., 1]) & (self.pos[:, None, 2] < self.pit_hi[..., 1])
        fall = ctl & self.grounded & (self.sup == 0) & (self.pos[:, 1] < -0.1) & (inp & self.pit_haz).any(1)
        fdmg = ((fall_h - self.hurt_h) / self.hurt_h).clamp(0, 1) * ~fall  # landing from higher than this body's limit hurts
        self.health = self.health - self.dmg_ent * hurt - (inp * self.pit_dmg).amax(1) * fall - fdmg
        hurt = hurt | (fdmg > 0)
        self.stun = torch.where(hurt, 4, self.stun)
        self.invuln = torch.where(hurt, 15, self.invuln)
        self.hurt_t = torch.where(hurt | fall, 2, self.hurt_t)
        dead = ctl & (self.health <= 0)
        # a test scene's trial ends by its clock (or once its collectibles are taken): a fade, then the scene is laid out again
        trial_end = torch.zeros_like(dead)
        if self.has["trial"]:
            self.tt = self.tt + live.long()
            trial_end = (self.trial_len > 0) & live & (self.fade_t == 0) & ~dead & ~fall & (
                (self.tt >= torch.where((self.trial_k >= 1) & (self.trial_next > 0), self.trial_next, self.trial_len))
                | (self.trial_end_pickup & ~(self.col_left & self.col_on).any(1) & self.col_on.any(1)))
            self.trial_k = (self.trial_k + trial_end.long()).clamp(max=N_TRIAL - 1)
        else:
            self.tt = self.tt + live.long()
        start_fade = fall | dead | trial_end
        self.fade_t = torch.where(start_fade, 2 * FADE, self.fade_t)
        self.fade_kind = torch.where(start_fade, torch.where(dead, 2, torch.where(trial_end, 3, 1)), self.fade_kind)
        dropped = start_fade[:, None] & (torch.arange(N_BALL, device=dev) == self.held[:, None])
        self.ball_vel = torch.where(dropped[..., None], torch.zeros_like(self.ball_vel), self.ball_vel)
        self.held = torch.where(start_fade, -1, self.held)
        ev.update(hurt=hurt | fall, fall=fall, death=dead)
        self.fade_t = (self.fade_t - (live & ~start_fade).long()).clamp(min=0)
        resp = live & (self.fade_t == FADE) & ~start_fade
        die = resp & (self.fade_kind == 2)
        scene = resp & (self.fade_kind == 3)
        tp = self.trial_pos.gather(1, self.trial_k[:, None, None].expand(-1, 1, 3)).squeeze(1)
        ty = self.trial_yaw.gather(1, self.trial_k[:, None]).squeeze(1)
        self.pos = torch.where(resp[:, None], torch.where(die[:, None], self.start_pos, torch.where(scene[:, None], tp, self.safe_pos)), self.pos)
        self.vel = torch.where(resp[:, None], torch.zeros_like(self.vel), self.vel)
        self.yaw = torch.where(die, self.start_yaw, torch.where(scene, ty, self.yaw))
        self.cam_yaw = torch.where(die, self.start_yaw, torch.where(scene, ty, self.cam_yaw))
        self.health = torch.where(die | scene, torch.ones_like(self.health), self.health)
        self.lives_left = self.lives_left - (die & (self.lives > 0)).long()
        self.over = die & (self.lives > 0) & (self.lives_left <= 0)
        self.grounded = self.grounded | resp
        self.sup = torch.where(resp, 0, self.sup)
        self.invuln = torch.where(resp, 20, self.invuln)
        ev["respawn"] = resp
        if self.has["trial"]:
            self._restore(scene)
            self.safe_pos = torch.where(scene[:, None], tp, self.safe_pos)
            self.spinning = (self.trial_spin > 0) & (self.trial_k >= 1) & (self.tt < self.trial_spin) & (self.trial_len > 0)
        dec = live.long()
        self.invuln, self.hurt_t, self.stun = ((t - dec).clamp(min=0) for t in (self.invuln, self.hurt_t, self.stun))
        if self.has["look"]:
            self._lookalikes(live)
        if self.has["mob"]:
            self._mobiles(pad, live)
        if self.has["mov"]:
            self._movers()
        if self.has["ui"]:
            pop = live & ctl & ~self.title_on & (self._u(self.ep_t * 8 + 5) < self.dlg_rate)
            self.dlg_on = self.dlg_on | pop
            self.dlg_id = self.dlg_id + pop.long()
            self.dlg_t = torch.where(self.dlg_on, self.dlg_t + 1, 0)
        self.ev = ev
        for k in EVENTS:
            self.counts[k] += ev[k]
        self.anim = self.anim + live.float()
        self.gait = self.gait + torch.hypot(self.vel[:, 0], self.vel[:, 2]) * dtw * 2 * math.pi / 1.2

        dp = self.pos - torch.stack([x0, y0, z0], -1)
        cfx, cfz = cy_.sin(), cy_.cos()
        self.ego = torch.stack([dp[:, 0] * cfx + dp[:, 2] * cfz, dp[:, 0] * cfz - dp[:, 2] * cfx, dp[:, 1], wrap(self.cam_yaw - cy_)], -1)
        self.blocked = ctl & ((torch.hypot(rx, ry) > 0.35) | (strafe != 0)) & (torch.hypot(dp[:, 0], dp[:, 2]) < 0.14)

    def _restore(self, m):
        # lay a test scene out again for its next trial (the body is placed by the respawn)
        m1, m2 = m[:, None], m[:, None, None]
        self.col_left = torch.where(m1, self.col_on, self.col_left)
        size = self.box_hi[:, CRATE] - self.box_lo[:, CRATE]
        self.box_lo[:, CRATE] = torch.where(m1, self.crate_spawn, self.box_lo[:, CRATE])
        self.box_hi[:, CRATE] = self.box_lo[:, CRATE] + size
        self.ball_pos = torch.where(m2, self.ball_spawn, self.ball_pos)
        self.ball_vel = torch.where(m2, 0.0, self.ball_vel)
        self.ent_pos = torch.where(m2, self.ent_pos0, self.ent_pos)
        self.ent_yaw = torch.where(m1, self.ent_yaw0, self.ent_yaw)
        self.ent_wp = torch.where(m2, self.ent_pos0[..., ::2], self.ent_wp)
        self.ent_state, self.ent_t = torch.where(m1, PATROL, self.ent_state), torch.where(m1, 0, self.ent_t)
        self.plate_lit, self.plate_t, self.sw_on = self.plate_lit & ~m1, torch.where(m1, 0, self.plate_t), self.sw_on & ~m
        self.box_hi[:, self.sw_ids, 1] = torch.where(m1, 0.12, self.box_hi[:, self.sw_ids, 1])
        self.box_hi[:, GATE, 1] = torch.where(m, self.gate_full, self.box_hi[:, GATE, 1])
        self.box_on[:, GATE] = torch.where(m, self.gate_has, self.box_on[:, GATE])
        self.con_open = self.con_open & ~m1
        self.box_hi[:, CON:CON + N_CON, 1] = torch.where(m1, self.con_full, self.box_hi[:, CON:CON + N_CON, 1])
        self.box_on[:, CON:CON + N_CON] = torch.where(m1, self.con_has, self.box_on[:, CON:CON + N_CON])
        self.con_first = torch.where(m, -1, self.con_first)
        self.tt = torch.where(m, 0, self.tt)

    def _route(self, ep, x, z):
        # the chaser's way to the body: a distance field over a grid of the arena, relaxed a few sweeps per tick so it follows
        # the body; the chaser heads for the neighbouring cell nearest the body
        a = self.arena
        cw, cd = (a[:, 2] - a[:, 0]) / GX, (a[:, 3] - a[:, 1]) / GZ
        gx = a[:, 0, None] + (torch.arange(GX, device=self.dev) + 0.5) * cw[:, None]
        gz = a[:, 1, None] + (torch.arange(GZ, device=self.dev) + 0.5) * cd[:, None]
        lo, hi, on = self.boxes()
        X, Z = gx[:, None, :, None], gz[:, :, None, None]
        blk = (on & (hi[..., 1] > self.step_h[:, None]) & (lo[..., 1] < 1.2))[:, None, None]
        mg = (self.ent_r[:, 0] + 0.05)[:, None, None, None]  # cells the chaser's body would not fit in
        blk = (blk & (X > lo[:, None, None, :, 0] - mg) & (X < hi[:, None, None, :, 0] + mg) & (Z > lo[:, None, None, :, 2] - mg)
               & (Z < hi[:, None, None, :, 2] + mg)).any(-1)
        pl, ph = self.pit_lo[:, None, None], self.pit_hi[:, None, None]
        blk = blk | (self.pit_on[:, None, None] & (X > pl[..., 0]) & (X < ph[..., 0]) & (Z > pl[..., 1]) & (Z < ph[..., 1])).any(-1)
        bi = ((x - a[:, 0]) / cw).long().clamp(0, GX - 1)
        bj = ((z - a[:, 1]) / cd).long().clamp(0, GZ - 1)
        src = (bj * GX + bi)[:, None]
        Dm = self.flow
        for _ in range(3):
            P = torch.nn.functional.pad(Dm, (1, 1, 1, 1), value=INF)
            Dm = torch.minimum(torch.minimum(P[:, 1:-1, :-2], P[:, 1:-1, 2:]) + cw[:, None, None], torch.minimum(P[:, :-2, 1:-1], P[:, 2:, 1:-1]) + cd[:, None, None])
            Dm = torch.where(blk, INF, Dm.clamp(max=INF)).view(self.n, -1).scatter(1, src, 0.0).view(self.n, GZ, GX)
        self.flow = Dm
        ci = ((ep[..., 0] - a[:, 0, None]) / cw[:, None]).long().clamp(0, GX - 1)
        cj = ((ep[..., 2] - a[:, 1, None]) / cd[:, None]).long().clamp(0, GZ - 1)
        P = torch.nn.functional.pad(Dm, (1, 1, 1, 1), value=INF).view(self.n, -1)
        off = torch.tensor([[-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 1], [1, -1], [1, 0], [1, 1]], device=self.dev)
        nj, ni = cj[..., None] + off[:, 0], ci[..., None] + off[:, 1]
        val = P.gather(1, ((nj + 1) * (GX + 2) + ni + 1).view(self.n, -1)).view(*nj.shape)
        k = val.argmin(-1, keepdim=True)
        tx_ = a[:, 0, None] + (ni.gather(-1, k)[..., 0] + 0.5) * cw[:, None] - ep[..., 0]
        tz_ = a[:, 1, None] + (nj.gather(-1, k)[..., 0] + 0.5) * cd[:, None] - ep[..., 2]
        dx, dz = x[:, None] - ep[..., 0], z[:, None] - ep[..., 2]
        direct = (torch.hypot(dx, dz) < 1.5 * torch.maximum(cw, cd)[:, None]) | (val.amin(-1) >= INF)
        return torch.where(direct, torch.atan2(dx, dz), torch.atan2(tx_, tz_))

    def _lookalikes(self, live):
        # look-alikes move with this world's body, binding and camera under pads from elsewhere (they pass through one another)
        p = self._others_pad(self.la_lag, self.la_hold, 0)
        J = N_LOOK
        s = self.stick[p[..., 0].clamp(0, CELLS - 1)]
        sx, sy = s[..., 0] * self.mirror[:, None], s[..., 1]
        cr, sr = self.stick_rot.cos()[:, None], self.stick_rot.sin()[:, None]
        rx, ry = sx * cr - sy * sr, sx * sr + sy * cr
        fn = (p[..., 1:] > 0).gather(2, self.btn_fn[:, None].expand(-1, J, -1)) & self.fn_on[:, None]
        lv = live[:, None].float()
        tank, fp = (self.ctrl_mode == 1)[:, None], (self.cam_kind == 0)[:, None]
        rate = torch.where(s.norm(dim=-1) > 0.75, self.turn_fast[:, None], 2 * self.turn_slow[:, None]) * rx * self.can[:, :1]
        yw = self.la_yaw + (torch.where(tank, rate, 0.0) + torch.where(fp, (fn[..., CAM_R].float() - fn[..., CAM_L].float()) * self.turn_fast[:, None], 0.0)) * lv
        ref = torch.where(tank | fp, yw, self.cam_yaw[:, None])
        strafe = fn[..., STRAFE_R].float() - fn[..., STRAFE_L].float()
        lat = torch.where(tank, strafe, rx + strafe)
        mx, mz = (ry * ref.sin() + lat * ref.cos()) * self.can[:, 1:2], (ry * ref.cos() - lat * ref.sin()) * self.can[:, 1:2]
        mag = torch.hypot(mx, mz)
        mx, mz = mx / mag.clamp(min=1), mz / mag.clamp(min=1)
        rel = ~tank & ~fp & (mag > 0.1)
        hd, lim = torch.atan2(mx, mz), (self.face_v * DT)[:, None] * lv
        yw = wrap(torch.where(rel, yw + torch.maximum(torch.minimum(wrap(hd - yw), lim), -lim), yw))
        th = torch.where(rel, wrap(hd - yw).cos().clamp(min=0) ** 2, 1.0)
        spd = self.move_v[:, None] * (1 + (self.dash_mul[:, None] - 1) * fn[..., DASH].float())
        tau = torch.where(mag > 0.1, self.tau_acc[:, None], self.tau_stop[:, None])
        bl = (1 - torch.exp(-DT / tau)) * lv
        v = self.la_vel
        vx, vz = v[..., 0] + (mx * th * spd - v[..., 0]) * bl, v[..., 2] + (mz * th * spd - v[..., 2]) * bl
        x0, y0, z0 = self.la_pos.unbind(-1)
        r = torch.full_like(x0, BODY_R)
        gr = v[..., 1] == 0
        stp = torch.where(gr, self.step_h[:, None], 0.0) + 1e-3
        x, z = self._sweep(x0, z0, vx * DT * lv, vz * DT * lv, y0, r, stp, y0 + BODY_H)[:2]
        W0, D = self.room_x1[:, :1], self.depth[:, None]
        x, z = x.clamp(min=0.3).minimum(W0 - 0.3), z.clamp(min=0.3).minimum(D - 0.3)
        jb = fn[..., JUMP]
        jmp = jb & ~self.la_jb & gr & live[:, None]
        vy = torch.where(jmp, self.jump_v[:, None], v[..., 1])
        y1 = y0 + (vy - 0.5 * self.grav[:, None] * DT) * DT * lv
        gh = self._ground(x, z, torch.maximum(y0, y1), step=stp)[0]
        land = y1 <= gh
        vy = torch.where(land, 0.0, vy - self.grav[:, None] * DT * lv)
        self.la_pos = torch.stack([x, torch.where(land, gh, y1), z], -1)
        self.la_vel = torch.stack([(x - x0) / DT, vy, (z - z0) / DT], -1)
        self.la_vel[..., 0] = torch.where(live[:, None], self.la_vel[..., 0], v[..., 0])
        self.la_vel[..., 2] = torch.where(live[:, None], self.la_vel[..., 2], v[..., 2])
        self.la_yaw, self.la_jb = yw, torch.where(live[:, None], jb, self.la_jb)

    def _mobiles(self, pad, live):
        # a mobile answers one secret button (held) or the stick's x, y or size; a decoy answers the same input on another
        # world's pad; a contingent mobile answers only inside its window of the trial clock
        def feats(p):
            s = self.stick[p[..., 0].clamp(0, CELLS - 1)]
            return torch.cat([(p[..., 1:] > 0).float(), s.abs(), s.norm(dim=-1, keepdim=True)], -1)

        own = feats(pad)[:, None].expand(-1, N_MOB, -1)
        oth = feats(self._others_pad(self.mob_lag, self.mob_lag % 13 + 2, 3))
        f = torch.where(self.mob_yoked[..., None], oth, own).gather(2, self.mob_src[..., None]).squeeze(-1)
        window = (self.tt[:, None] >= self.mob_t0[:, None]) & (self.tt[:, None] < self.mob_t1[:, None])
        self.mob_drive = f * (window | self.mob_yoked) * self.mob_on * live[:, None]
        lv = live[:, None].float()
        self.mob_level = self.mob_level + (self.mob_drive - self.mob_level) * 0.5 * lv
        self.mob_phase = self.mob_phase + 2 * math.pi * 0.7 * self.mob_drive * DT

    def _movers(self):
        # balls rolling between two points with a rest at each end; in a test scene a one-way roll to this trial's spot
        T, dw = self.mov_T, self.mov_dwell
        b = torch.where((self.trial_len > 0)[:, None, None], self.mov_dst.gather(1, self.trial_k[:, None, None, None].expand(-1, 1, N_MOV, 3)).squeeze(1), self.mov_b)
        a = self.mov_a
        t = self.tt[:, None].float()
        u = torch.where(self.mov_loop, t % (2 * (T + dw)), t.minimum(T + dw))
        f1 = ((u - dw) / T).clamp(0, 1)
        f2 = ((u - 2 * dw - T) / T).clamp(0, 1)
        frac = torch.where(u < T + 2 * dw, f1, 1 - f2)
        self.mov_pos = a + (b - a) * frac[..., None]
