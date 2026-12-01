import torch

from couch.sim.proc3d_world import (BODY_H, CEIL, CRATE, DISABLED, FADE, GLASS, GROUND, HAZARD, INF, N_BALL, N_BOX, N_COL, N_ENT, N_LOOK,
                                    N_MOB, N_MOV, PITM, PLATM, RAMP, SEE, SWITCHM, WIND)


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


class Render:
    def _camera(self):
        x, y, z = self.pos.unbind(-1)
        fp, fixed = self.cam_kind == 0, self.cam_kind == 3
        cfx, cfz = self.cam_yaw.sin(), self.cam_yaw.cos()
        pivot = torch.stack([x, y.clamp(min=0) + 1.2, z], -1)
        # the nominal boom and two craned-up ones: a blocked camera rises over the avatar instead of collapsing into it
        L = torch.hypot(self.cam_dist, self.cam_h)
        el = torch.stack([torch.atan2(self.cam_h, self.cam_dist), torch.full_like(x, 1.0), torch.full_like(x, 1.4)], 1)
        up = torch.minimum(L[:, None] * el.sin(), (self.ceil_h - 0.25 - pivot[:, 1])[:, None])
        seg = torch.stack([-cfx[:, None] * L[:, None] * el.cos(), up, -cfz[:, None] * L[:, None] * el.cos()], -1)
        o, sg = pivot[:, None, None], seg[:, :, None]
        lo, hi, on = self.boxes()
        tn, tf, _a = slab(o, sg, lo[:, None], hi[:, None])
        tb = torch.where(on[:, None] & (tn < tf) & (tf > 0) & (tn < 1), tn.clamp(min=0), 1.0).amin(-1)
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
        fc, fl = self.fixed_view() if self.has["fixed"] else (ro, ro + 1)
        ro = torch.where(fixed[:, None], fc, ro)
        ahead = torch.stack([cfx, torch.full_like(x, -0.3), cfz], -1)
        near = (pivot - cam3).norm(dim=-1)
        to_av = torch.where((near < 0.05)[:, None], ahead, pivot - cam3)
        look = torch.where(fp[:, None], torch.stack([cfx * cp.cos(), cp.sin(), cfz * cp.cos()], -1), to_av)
        look = torch.where(fixed[:, None], fl - fc, look)
        f = look / look.norm(dim=-1, keepdim=True)
        r = torch.stack([f[:, 2], torch.zeros_like(x), -f[:, 0]], -1)
        r = r / r.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        return ro, f, r, torch.cross(f, r, dim=-1), (~fp & (near > 0.35)) | fixed

    def fixed_view(self):
        # a fixed camera high in a corner of the room the body is in, aimed at the room's centre
        room = (self.pos[:, 0:1] > self.room_x1[:, :2]).sum(1, keepdim=True)
        x0, x1 = self.room_x0.gather(1, room)[:, 0], self.room_x1.gather(1, room)[:, 0]
        cc = self.cam_corner.float()
        h = torch.minimum(self.wall_h, self.ceil_h) - 0.35
        cam = torch.stack([x0 + 0.45 + cc[:, 0] * (x1 - x0 - 0.9), h, 0.45 + cc[:, 1] * (self.depth - 0.9)], -1)
        return cam, torch.stack([(x0 + x1) / 2, torch.full_like(h, 0.3), self.depth / 2], -1)

    def _spheres(self, show):
        n, dev, k = self.n, self.dev, self.anim
        x, y, z = self.pos.unbind(-1)
        fwd = torch.stack([self.yaw.sin(), torch.zeros_like(x), self.yaw.cos()], -1)
        up = torch.tensor([0.0, 1.0, 0.0], device=dev)
        bob = 0.12 * (k[:, None] * 0.6 + torch.arange(N_COL, device=dev) * 1.7).sin() * self.shine[:, None]
        st = self.ent_state
        wind, dis = st == WIND, st == DISABLED
        charge = torch.where(wind, (1 - self.ent_t.float() / self.ent_tw.float()).clamp(0, 1), 0.0)
        # wind-up cues, one per world: 0 colour flash, 1 rearing up, 2 glow ring on the floor (drawn in _render), 3 shake
        cue = self.ent_cue[:, None]
        flash = wind & (cue == 0)
        rear = torch.where(wind & (cue == 1), 0.25 + 0.55 * charge, 0.0)
        esy = torch.where(dis, 0.4, 1.0 + rear)
        side = torch.stack([self.ent_yaw.cos(), torch.zeros_like(self.ent_yaw), -self.ent_yaw.sin()], -1)
        shake = torch.where(wind & (cue == 3), 0.55 * self.ent_r * torch.where(self.ent_t % 2 == 0, 1.0, -1.0), 0.0)
        efw = torch.stack([self.ent_yaw.sin(), torch.zeros_like(self.ent_yaw), self.ent_yaw.cos()], -1)
        ecen = self.ent_pos + up * (self.ent_r * esy + self.ent_r * rear)[..., None] + side * shake[..., None]
        hot = torch.where((self.ent_t % 2 == 0)[..., None], torch.ones_like(self.ent_col), self.cue_col[:, None])
        ecol = torch.where(flash[..., None], hot, self.ent_col)
        eface = torch.where(flash[..., None], hot, self.ent_face)
        ecol = torch.where(dis[..., None], torch.full_like(self.ent_col, 0.35), ecol)
        av = (show & ~((self.invuln > 0) & (self.invuln % 2 == 1)))[:, None]
        gbob = (0.07 * (torch.hypot(self.vel[:, 0], self.vel[:, 2]) / self.move_v).clamp(0, 1) * self.grounded * self.gait.sin().abs())[:, None] * up
        head = self.pos + up * 1.18 + gbob
        cen = [self.col_pos + up * bob[..., None], self.ball_pos, self.lamp_pos[:, None], ecen, ecen + efw * (self.ent_r * 0.92)[..., None] + up * 0.05,
               (self.pos + up * 0.55 + gbob)[:, None], head[:, None], (head + fwd * 0.24)[:, None]]
        one = torch.ones(n, 1, device=dev)
        rad = [0.22 * one.expand(n, N_COL), self.ball_r, 0.2 * one, self.ent_r, 0.32 * self.ent_r, 0.3 * one, 0.25 * one, 0.07 * one]
        sy = [one.expand(n, N_COL + N_BALL + 1), esy, one.expand(n, N_ENT), 1.35 * one, one, one]
        lamp = torch.where(self.sw_on[:, None], self.sw_col, torch.full_like(self.sw_col, 0.12))
        col = [self.col_col[:, None].expand(n, N_COL, 3), self.ball_col, lamp[:, None], ecol,
               torch.where(flash[..., None], hot, self.ent_col * 0.4), self.av_col]
        eon = self.ent_on
        on = [self.col_left, self.ball_on, torch.ones_like(one, dtype=torch.bool), eon, eon & ~dis, av, av, av]
        emis = [self.shine[:, None].expand(n, N_COL), torch.zeros(n, N_BALL, device=dev, dtype=torch.bool), one > 0, flash, flash,
                torch.zeros(n, 3, device=dev, dtype=torch.bool)]
        zero3 = torch.zeros(n, 1, 3, device=dev)
        front = [zero3.expand(n, N_COL + N_BALL + 1, 3), efw * (~dis)[..., None], zero3.expand(n, N_ENT, 3), zero3, fwd[:, None], zero3]
        face = [zero3.expand(n, N_COL + N_BALL + 1, 3), eface, zero3.expand(n, N_ENT, 3), zero3, self.av_col[:, 2:3], zero3]
        crate_c = (self.box_lo[:, CRATE] + self.box_hi[:, CRATE]) / 2
        # shadow casters (x, z, radius, top, bottom): the body's is drawn whenever the body is (and always in first person)
        bsh = (show | (self.cam_kind == 0)).float()
        cy0 = self.box_lo[:, CRATE, 1]
        casters = [torch.stack([x, z, 0.38 * bsh, y + BODY_H, y], -1)[:, None]] + \
                  [torch.stack([self.ent_pos[..., 0], self.ent_pos[..., 2], self.ent_r * eon, self.ent_pos[..., 1] + 2 * self.ent_r, self.ent_pos[..., 1]], -1)] + \
                  [torch.stack([crate_c[:, 0], crate_c[:, 2], (self.box_hi[:, CRATE, 0] - self.box_lo[:, CRATE, 0]) * 0.6, self.box_hi[:, CRATE, 1], cy0], -1)[:, None]] + \
                  [torch.stack([self.ball_pos[..., 0], self.ball_pos[..., 2], self.ball_r * self.ball_on, self.ball_pos[..., 1] + self.ball_r,
                                self.ball_pos[..., 1] - self.ball_r], -1)]
        if self.has["look"]:  # look-alikes: a body and a head with the body's face
            lp, lfw = self.la_pos, torch.stack([self.la_yaw.sin(), torch.zeros_like(self.la_yaw), self.la_yaw.cos()], -1)
            tint = self.av_col[:, None] * self.la_tint[..., None, :]
            cen += [lp + up * 0.55, lp + up * 1.18]
            rad += [0.3 * one.expand(n, N_LOOK), 0.25 * one.expand(n, N_LOOK)]
            sy += [1.35 * one.expand(n, N_LOOK), one.expand(n, N_LOOK)]
            col += [tint[:, :, 0], tint[:, :, 1]]
            on += [self.la_on, self.la_on]
            emis += [torch.zeros(n, 2 * N_LOOK, device=dev, dtype=torch.bool)]
            front += [zero3.expand(n, N_LOOK, 3), lfw]
            face += [zero3.expand(n, N_LOOK, 3), tint[:, :, 2]]
            casters += [torch.stack([lp[..., 0], lp[..., 2], 0.38 * self.la_on, lp[..., 1] + BODY_H, lp[..., 1]], -1)]
        if self.has["mob"]:  # mobiles: an orbiting pair; kind 0 orbits, 1 bobs, 2 lights up
            ph, lv, kd = self.mob_phase, self.mob_level, self.mob_kind
            off = torch.stack([ph.cos(), torch.zeros_like(ph), ph.sin()], -1) * 0.35
            lift = (up * (0.45 * lv * (kd == 1))[..., None])
            a0 = self.mob_anchor + lift
            bright = torch.where(kd == 2, 0.25 + 0.75 * lv, 1.0)[..., None]
            cen += [a0 + off, a0 - off]
            rad += [0.17 * one.expand(n, 2 * N_MOB)]
            sy += [one.expand(n, 2 * N_MOB)]
            col += [self.mob_col * bright, self.mob_col * bright]
            on += [self.mob_on, self.mob_on]
            emis += [(kd == 2).repeat(1, 2)]
            front += [zero3.expand(n, 2 * N_MOB, 3)]
            face += [zero3.expand(n, 2 * N_MOB, 3)]
        if self.has["mov"]:
            cen += [self.mov_pos]
            rad += [self.mov_r]
            sy += [one.expand(n, N_MOV)]
            col += [self.mov_col]
            on += [self.mov_on]
            emis += [torch.zeros(n, N_MOV, device=dev, dtype=torch.bool)]
            front += [zero3.expand(n, N_MOV, 3)]
            face += [zero3.expand(n, N_MOV, 3)]
            casters += [torch.stack([self.mov_pos[..., 0], self.mov_pos[..., 2], self.mov_r * self.mov_on, self.mov_pos[..., 1] + self.mov_r,
                                     self.mov_pos[..., 1] - self.mov_r], -1)]
        cat = lambda t: torch.cat(t, 1)
        ring = torch.stack([self.ent_pos[..., 0], self.ent_pos[..., 2], self.ent_r * ((self.ent_cue[:, None] == 2) & wind & eon),
                            0.5 + 0.5 * charge], -1)
        return cat(cen), cat(rad), cat(sy), cat(col), cat(on), cat(emis), cat(front), cat(face), cat(casters), ring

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
        cen, rad, ssy, scol, son, sem, sfr, sface, casters, ring = sph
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
        lo, hi, bon = (t[sl] for t in self.boxes())
        bmat = self.box_mat[sl, :lo.shape[1]]
        tn, tf = self._slab(lo, hi, ro, inv)
        hitb = bon[:, None] & (tn < tf) & (tn > 1e-3)
        if self.has["see"]:
            see = (bmat == SEE[0]) | (bmat == SEE[1])
            tsee, ksee = torch.where(hitb & see[:, None], tn, INF).min(-1)
            hitb = hitb & ~see[:, None]
        tbox, kb = torch.where(hitb, tn, INF).min(-1)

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

        def face_of(p, blo, bhi):
            dl, dh = (p - blo).abs(), (p - bhi).abs()
            ax = torch.minimum(dl, dh).argmin(-1)
            sg = torch.where(dl.gather(-1, ax[..., None]) < dh.gather(-1, ax[..., None]), -1.0, 1.0)
            return ax, torch.nn.functional.one_hot(ax, 3).float() * sg

        isw = kind == 3
        blo = torch.where(isw[..., None], g3(wl, kw), g3(lo, kb))
        bhi = torch.where(isw[..., None], g3(wh, kw), g3(hi, kb))
        ax, bn = face_of(p, blo, bhi)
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
        mat = torch.where(kind == 1, torch.where(pit_floor, torch.where(haz, HAZARD, GROUND), PITM), torch.where(kind == 2, bmat.gather(1, kb),
                          torch.where(isw, RAMP, torch.where(kind == 5, CEIL, GROUND))))
        sc = self.mat_sc[sl].gather(1, mat)
        uu = torch.where(nrm[..., 0].abs() > 0.5, pz, px) * sc
        vv = torch.where(nrm[..., 1].abs() > 0.5, pz, py) * sc
        tex = self._tex(uu, vv, self.mat_fam[sl].gather(1, mat), self.anim[sl, None])
        c1, c2 = g3(self.mat_c1[sl], mat), g3(self.mat_c2[sl], mat)
        col = c2 + (c1 - c2) * tex[..., None]
        if self.has["path"]:  # a path decal on the floor through its waypoints
            pp = self.path_pts[sl]
            a0, a1 = pp[:, None, :-1], pp[:, None, 1:]
            sv = a1 - a0
            q2 = torch.stack([px, pz], -1)[:, :, None]
            tt = (((q2 - a0) * sv).sum(-1) / (sv * sv).sum(-1).clamp(min=1e-6)).clamp(0, 1)
            dpath = (a0 + sv * tt[..., None] - q2).norm(dim=-1).amin(-1)
            onp = (kind == 0) & self.path_on[sl, None] & (dpath < self.path_w[sl, None])
            col = torch.where(onp[..., None], self.mat_c1[sl, PLATM][:, None] * (0.75 + 0.25 * tex[..., None]), col)
        # fine detail for close surfaces, each octave faded out once a pixel covers half its period
        fpix = 2 * t / (foc[:, None] * self.H)
        det = sum(a * (1 - fpix * sc * fq).clamp(0, 1) * (vnoise(uu * fq + o, vv * fq - o) - 0.5) for a, fq, o in ((0.8, 4.0, 0.0), (0.8, 13.0, 3.1), (0.8, 37.0, 7.7)))
        col = col * (1 + det)[..., None] + 0.12 * det[..., None]
        lit = (kind == 2) & (mat == SWITCHM) & self.plate_lit[sl].gather(1, self.plate_of[kb.clamp(max=N_BOX - 1)])
        col = torch.where(lit[..., None], self.sw_col[sl, None] * (0.8 + 0.2 * tex[..., None]), col)
        col = torch.where((kind == 4)[..., None], spc, col)

        sun = self.sun[sl][:, None]
        light = self.amb[sl, None] + self.sun_k[sl, None] * (nrm * sun).sum(-1).clamp(min=0)
        light = light * torch.where(kind == 1, torch.exp(py.clamp(max=0) * 0.45), 1.0)
        emis = ((kind == 4) & sem.gather(1, ks)) | ((kind == 1) & pit_floor & haz) | lit
        col = col * torch.where(emis, 1.0, light)[..., None]
        glow = torch.where((kind == 1) & ~pit_floor & haz, 0.8 * torch.exp(-(py + dq).clamp(min=0) * 1.3), 0.0)
        col = col + self.mat_c1[sl, HAZARD][:, None] * glow[..., None]
        pd_ = torch.hypot((pl[:, None, :, 0] - px[..., None]).clamp(min=0) + (px[..., None] - ph[:, None, :, 0]).clamp(min=0),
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
        if self.has["ring"]:  # the glow-ring cue: a bright ring on the floor around a winding-up entity
            rd = torch.hypot(px[..., None] - ring[:, None, :, 0], pz[..., None] - ring[:, None, :, 1]) / ring[:, None, :, 2].clamp(min=1e-3)
            rg = ((rd > 1.25) & (rd < 1.25 + ring[:, None, :, 3] * 0.9) & (ring[:, None, :, 2] > 0) & (py[..., None] < 0.2)).any(-1) & (nrm[..., 1] > 0.5)
            col = torch.where(rg[..., None], self.cue_col[sl, None], col)

        st_, sh_ = self.sky_top[sl][:, None], self.sky_hor[sl][:, None]
        skyc = sh_ + (st_ - sh_) * dy.clamp(min=0)[..., None] ** 0.6
        cl_ = vnoise(sdiv(dx, dy.clamp(min=0.05)) * 2 + self.anim[sl, None] * 0.01, sdiv(dz, dy.clamp(min=0.05)) * 2)
        skyc = skyc + (1 - skyc) * ((cl_ - 0.55).clamp(min=0) * 2.2 * self.clouds[sl, None] * (dy > 0.02))[..., None]
        skyc = torch.where(((d * sun).sum(-1) > 0.996)[..., None], torch.full_like(skyc, 1.0), skyc)
        col = torch.where((t >= INF)[..., None], skyc, col)
        tf_ = t
        if self.has["see"]:  # see-through boxes in front: fences show a lattice, glass only a faint tint and its rim
            front_ = tsee < t
            ps = ro[:, None] + d * tsee.clamp(max=200)[..., None]
            slo, shi = g3(lo, ksee), g3(hi, ksee)
            sax, _n = face_of(ps, slo, shi)
            ua = torch.where(sax == 0, ps[..., 2], ps[..., 0])
            va = torch.where(sax == 1, ps[..., 2], ps[..., 1])
            sm = bmat.gather(1, ksee)
            bar = ((ua * 5) % 1 < 0.16) | ((va * 5) % 1 < 0.16)
            j0 = torch.minimum(ps[..., 0] - slo[..., 0], shi[..., 0] - ps[..., 0])
            j1 = torch.minimum(ps[..., 1] - slo[..., 1], shi[..., 1] - ps[..., 1])
            j2 = torch.minimum(ps[..., 2] - slo[..., 2], shi[..., 2] - ps[..., 2])
            rim = torch.where(sax == 0, torch.minimum(j1, j2), torch.where(sax == 1, torch.minimum(j0, j2), torch.minimum(j0, j1))) < 2 * ew
            alpha = torch.where(sm == GLASS, torch.where(rim, 0.35, 0.07), torch.where(rim | bar, 0.9, 0.12)) * front_
            gc = g3(self.mat_c1[sl], sm) * (self.amb[sl, None] + 0.5 * self.sun_k[sl, None])[..., None]
            col = col * (1 - alpha[..., None]) + gc * alpha[..., None]
            tf_ = torch.where(front_ & (alpha > 0.5), tsee, t)
        fog = (1 - torch.exp(-tf_.clamp(max=200) * self.fog_k[sl, None]))[..., None]
        fogged = col * (1 - fog) + self.fog_col[sl][:, None] * fog
        return torch.where((tf_ >= INF)[..., None], col, fogged)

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

    def _glyphs(self, X, Y, x0, y0, gw, gh, seed):
        # rows of random 3x5 glyphs in cells of gw x gh (screen units) from (x0, y0); spaces where a cell's hash is low
        cu, cv = (X - x0) / gw, (Y - y0) / gh
        ci, ri = cu.floor(), cv.floor()
        u, v = ((cu - ci) * 4).floor(), ((cv - ri) * 6).floor()
        s = seed[:, None, None] * 7.31
        bit = hsh(ci * 5.1 + s + u * 0.37, ri * 3.7 + v * 1.13 + s * 0.5) > 0.45
        word = hsh(ci + s, ri * 9.1 - s) > 0.18
        return bit & word & (u < 3) & (v < 5) & (cu >= 0) & (cv >= 0)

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
        img = img * (~self.spinning).float()[:, None, None, None]  # eyes covered while being spun
        cx, cy = (X - 0.5).abs(), (Y - 0.5).abs()
        icon = (cx > 0.025) & (cx < 0.075) & (cy < 0.11)
        frame = self.pause_box[:, None, None] & (cx < 0.3) & (cy < 0.22) & ~((cx < 0.285) & (cy < 0.205))
        dim = torch.where((icon | frame)[..., None], self.pause_col[:, None, None], img * 0.35)
        img = torch.where(self.paused[:, None, None, None], dim, img)
        if self.has["ui"]:
            # dialog: a dark box over the lower third with rows of glyphs; title: a full card with a big glyph logo and a blinking bar
            box = (X > 0.05) & (X < 0.95) & (Y > 0.66) & (Y < 0.95)
            rim = box & ~((X > 0.065) & (X < 0.935) & (Y > 0.675) & (Y < 0.935))
            g = self._glyphs(X, Y, 0.09, 0.70, 0.055, 0.075, self.dlg_id.float() + self.seed_w.float() % 1000)
            dl = torch.where((g | rim)[..., None], self.glyph_col[:, None, None], torch.where(box[..., None], self.dlg_col[:, None, None], img * 0.8))
            img = torch.where(self.dlg_on[:, None, None, None], dl, img)
            logo = self._glyphs(X, Y, 0.14, 0.25, 0.12, 0.17, self.seed_w.float() % 997) & (X < 0.86) & (Y < 0.6)
            blink = ((self.ep_t // 5) % 2 == 0)[:, None, None] & (cx < 0.22) & ((Y - 0.78).abs() < 0.025)
            tl = torch.where((logo | blink)[..., None], self.glyph_col[:, None, None], self.title_col[:, None, None] * (0.8 + 0.2 * Y[..., None]))
            img = torch.where(self.title_on[:, None, None, None], tl, img)
        return img

