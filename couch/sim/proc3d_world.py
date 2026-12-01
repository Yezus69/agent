import math

import torch

N_BOX, N_WED, N_PIT, N_COL, N_BALL, N_ENT, N_MAT = 19, 4, 2, 6, 2, 2, 11
GATE, BRIDGE, PLAT, ISLE, CRATE, SWITCH = 10, 11, 13, 15, 17, 18
GROUND, WALL, PLATM, BRIDGEM, GATEM, CRATEM, SWITCHM, PITM, HAZARD, CEIL, RAMP = range(N_MAT)
FLAT, CHASM, GAP, STEP, JUMP, HIGH = range(6)
BANDS = ("flat", "chasm+bridge", "jump gap", "step ledge", "jump ledge", "high ledge+ramp")
FUNCS = ("jump", "interact", "cam_left", "cam_right", "strafe_left", "strafe_right", "dash", "pause")
CAMS = ("first", "follow", "orbit")
BODY_R, BODY_H = 0.3, 1.5


def hsv(h, s, v):
    k = (torch.stack([5 + h * 6, 3 + h * 6, 1 + h * 6], -1)) % 6
    return v[..., None] * (1 - s[..., None] * torch.minimum(k, 4 - k).clamp(0, 1))


def generate(m, nb, gen, dev):
    def U(lo, hi, *s):
        return torch.rand((m, *s), generator=gen, device=dev) * (hi - lo) + lo

    def P(p, *s):
        return torch.rand((m, *s), generator=gen, device=dev) < p

    def f(a):
        return torch.as_tensor(a, dtype=torch.float32, device=dev).expand(m)

    w = {}
    g, jh, v = U(12.0, 30.0), U(0.9, 1.7), U(3.0, 6.0)
    jv = (2 * g * jh).sqrt()
    w.update(grav=g, jump_h=jh, jump_v=jv, move_v=v, turn_v=U(2.0, 4.5), tau_acc=U(-3.5, -1.05).exp(),
             tau_stop=U(-3.5, -0.22).exp(), traction=U(math.radians(25), math.radians(45)), step_h=U(0.25, 0.45),
             dash_mul=U(1.3, 1.8), push_k=U(0.5, 1.0), dmg_pit=U(0.25, 1.0), dmg_ent=U(0.2, 0.45),
             throw_v=U(5.0, 9.0), throw_up=U(2.0, 4.5), gate_t=U(0.8, 2.0))

    c = U(0, 1)
    cam = (c > 0.4).long() + (c > 0.75).long()
    third = cam > 0
    w.update(cam_kind=cam, ctrl_mode=torch.where(third, P(0.25), P(0.6)).long(), stick_rot=U(-math.pi, math.pi),
             mirror=torch.where(P(0.5), -1.0, 1.0), btn_fn=torch.rand(m, nb, generator=gen, device=dev).argsort(1)[:, :len(FUNCS)],
             focal=U(0.75, 1.4), eye_h=U(1.2, 1.6), cam_dist=U(2.8, 5.0), cam_h=U(0.6, 2.0),
             cam_pitch=U(-0.45, 0.05), follow=U(0.06, 0.25))

    # rooms 0 | 1 | 2 along +x; rooms 1 and 2 each carry one must-cross band sized from this episode's physics
    weights = torch.tensor([0.1, 0.25, 0.2, 0.1, 0.15, 0.2], device=dev)
    band = torch.multinomial(weights.expand(2 * m, 6), 1, replacement=True, generator=gen).view(m, 2)
    pit_b, ledge, ramp = (band == CHASM) | (band == GAP), band >= STEP, band == HIGH
    step, trac, jh2 = w["step_h"][:, None], w["traction"][:, None], jh[:, None]
    reach = (v * 2 * jv / g)[:, None]
    gap = 0.6 + U(0, 1, 2) * (0.55 * reach - 0.6).clamp(min=0)
    e_pit = torch.where(band == CHASM, U(2.5, 4.5, 2), gap)
    h = torch.where(band == STEP, U(0.5, 0.9, 2) * step,
                    torch.where(band == JUMP, step + 0.12 + U(0, 1, 2) * (0.75 * jh2 - step - 0.12).clamp(min=0), jh2 + U(0.25, 0.9, 2)))
    th_r = (trac - U(0.1, 0.35, 2)).clamp(min=0.15)
    th_s = (trac + U(0.15, 0.5, 2)).clamp(max=1.25)
    steep = ledge & P(0.7, 2)
    l_r = torch.where(ramp, h / th_r.tan(), torch.zeros_like(h))
    l_s = torch.where(steep, h / th_s.tan(), torch.zeros_like(h))
    lead, pw = torch.maximum(l_r, l_s), U(2.0, 4.0, 2)
    m_in = torch.where(band == GAP, U(2.4, 3.2, 2), U(1.6, 2.6, 2))  # room for a run-up before a gap
    core = torch.where(pit_b, e_pit, torch.where(ledge, lead + pw, torch.zeros_like(h)))
    width = torch.where(band == FLAT, U(5.0, 8.0, 2), m_in + core + U(2.4, 4.0, 2))
    W0, D = U(6.5, 9.5), U(7.0, 11.0)
    thick = torch.where(P(0.35, 2), U(1.5, 4.0, 2), U(0.5, 0.7, 2))
    wx0 = torch.stack([W0, W0 + thick[:, 0] + width[:, 0]], 1)
    wx1 = wx0 + thick
    rx0 = torch.stack([torch.zeros_like(W0), wx1[:, 0], wx1[:, 1]], 1)
    rx1 = torch.stack([W0, wx0[:, 1], wx1[:, 1] + width[:, 1]], 1)
    L = rx1[:, 2]
    rs = rx0[:, 1:]

    wd = U(1.4, 2.4, 2)
    dz = 0.3 + U(0, 1, 2) * (D[:, None] - wd - 0.6)
    crate_h = U(0.45, 0.75) * jh
    dh = (crate_h + BODY_H + 0.35).clamp(min=2.4)[:, None] + U(0.0, 0.5, 2)
    indoor = P(0.45)
    top = torch.maximum(dh.amax(1) + 0.6, 2 * jh + 1.6)  # no jump from the highest plateau clears a wall
    wall_h = torch.where(indoor, top + U(0.0, 1.4), torch.maximum(top, U(3.5, 6.0)))

    lo = torch.zeros(m, N_BOX, 3, device=dev)
    hi = torch.zeros(m, N_BOX, 3, device=dev)
    on = torch.zeros(m, N_BOX, dtype=torch.bool, device=dev)
    mat = torch.zeros(m, N_BOX, dtype=torch.long, device=dev)

    def box(k, x0, x1, y0, y1, z0, z1, mt, o=True):
        lo[:, k] = torch.stack([f(x0), f(y0), f(z0)], -1)
        hi[:, k] = torch.stack([f(x1), f(y1), f(z1)], -1)
        mat[:, k], on[:, k] = mt, torch.as_tensor(o, device=dev).expand(m)

    box(0, -0.5, 0.0, 0.0, wall_h, -0.5, D + 0.5, WALL)
    box(1, L, L + 0.5, 0.0, wall_h, -0.5, D + 0.5, WALL)
    box(2, -0.5, L + 0.5, 0.0, wall_h, -0.5, 0.0, WALL)
    box(3, -0.5, L + 0.5, 0.0, wall_h, D, D + 0.5, WALL)
    for j in range(2):
        xa, xb, z0, z1 = wx0[:, j], wx1[:, j], dz[:, j], dz[:, j] + wd[:, j]
        box(4 + 3 * j, xa, xb, 0.0, wall_h, 0.0, z0, WALL)
        box(5 + 3 * j, xa, xb, 0.0, wall_h, z1, D, WALL)
        box(6 + 3 * j, xa, xb, dh[:, j], wall_h, z0, z1, WALL)

    gi = P(0.5).long()

    def sel(t):
        return t.gather(1, gi[:, None]).squeeze(1)

    gx = (sel(wx0) + sel(wx1)) / 2
    box(GATE, gx - 0.12, gx + 0.12, 0.0, sel(dh), sel(dz), sel(dz) + sel(wd), GATEM)
    w.update(gate_door=gi, gate_full=sel(dh), lamp_pos=torch.stack([sel(wx0) - 0.1, sel(dh) + 0.3, sel(dz) + sel(wd) / 2], -1))

    px0 = rs + m_in
    px1 = px0 + e_pit
    wb = U(0.7, 1.3, 2)
    zb = wb / 2 + 0.6 + U(0, 1, 2) * (D[:, None] - wb - 1.2)
    qx0 = px0 + lead
    qx1 = qx0 + pw
    for j in range(2):
        box(BRIDGE + j, px0[:, j] - 0.3, px1[:, j] + 0.3, -0.3, 0.05, zb[:, j] - wb[:, j] / 2, zb[:, j] + wb[:, j] / 2, BRIDGEM, band[:, j] == CHASM)
        box(PLAT + j, qx0[:, j], qx1[:, j], 0.0, h[:, j], 0.0, D, PLATM, ledge[:, j])

    hz = D[:, None] / 2
    low = P(0.5, 2)
    wr, ws = U(1.2, 2.2, 2), U(1.2, 2.2, 2)
    zr = torch.where(low, 0.3, hz + 0.3) + U(0, 1, 2) * (hz - wr - 0.6).clamp(min=0)
    zs = torch.where(low, hz + 0.3, 0.3) + U(0, 1, 2) * (hz - ws - 0.6).clamp(min=0)
    wlo = torch.zeros(m, N_WED, 3, device=dev)
    whi = torch.zeros(m, N_WED, 3, device=dev)
    for j in range(2):
        wlo[:, 2 * j] = torch.stack([qx0[:, j] - l_r[:, j], torch.zeros_like(D), zr[:, j]], -1)
        whi[:, 2 * j] = torch.stack([qx0[:, j], h[:, j], zr[:, j] + wr[:, j]], -1)
        wlo[:, 2 * j + 1] = torch.stack([qx0[:, j] - l_s[:, j], torch.zeros_like(D), zs[:, j]], -1)
        whi[:, 2 * j + 1] = torch.stack([qx0[:, j], h[:, j], zs[:, j] + ws[:, j]], -1)
    w.update(wed_lo=wlo, wed_hi=whi, wed_on=torch.stack([ramp[:, 0], steep[:, 0], ramp[:, 1], steep[:, 1]], 1),
             pit_lo=torch.stack([px0, torch.zeros_like(px0)], -1), pit_hi=torch.stack([px1, D[:, None].expand(m, 2)], -1),
             pit_d=U(2.5, 4.5, 2), pit_on=pit_b)

    # room 0: start, islands, crate and ball each in their own quadrant
    perm = torch.rand(m, 4, generator=gen, device=dev).argsort(1)
    qcx = W0[:, None] * (0.25 + 0.5 * (perm % 2))
    qcz = D[:, None] * (0.25 + 0.5 * (perm // 2))
    ihs = U(0.6, 1.0, 2, 2)
    icx = torch.minimum(torch.maximum(qcx[:, 1:3], 1.2 + ihs[..., 0]), W0[:, None] - 1.2 - ihs[..., 0])
    icz = torch.minimum(torch.maximum(qcz[:, 1:3], 1.2 + ihs[..., 1]), D[:, None] - 1.2 - ihs[..., 1])
    i1 = torch.where(P(0.5), U(0.5, 0.9) * step[:, 0], step[:, 0] + 0.1 + U(0, 1) * (0.75 * jh - step[:, 0] - 0.1).clamp(min=0))
    i2 = jh + 0.15 + U(0, 1) * (crate_h - 0.3 * jh - 0.15).clamp(min=0)
    ion = torch.stack([P(0.85), P(0.5) & (crate_h - 0.3 * jh > 0.1)], 1)
    ih = torch.stack([i1, i2], 1)
    for j in range(2):
        box(ISLE + j, icx[:, j] - ihs[:, j, 0], icx[:, j] + ihs[:, j, 0], 0.0, ih[:, j], icz[:, j] - ihs[:, j, 1], icz[:, j] + ihs[:, j, 1], PLATM, ion[:, j])
    chs = U(0.4, 0.65)
    ccx, ccz = qcx[:, 3] - 0.5, qcz[:, 3] - 0.5
    box(CRATE, ccx - chs, ccx + chs, 0.0, crate_h, ccz - chs, ccz + chs, CRATEM)
    toward = torch.where(perm[:, 0] // 2 == 0, 1.2, -1.2)
    # a door-1 switch lies past band 1, so no one-way obstacle can strand the body between the switch and its gate
    bend = rs[:, 0] + m_in[:, 0] + core[:, 0]
    sx = torch.where(gi == 0, qcx[:, 0], bend + 0.6 + U(0, 1) * (wx0[:, 1] - bend - 1.7).clamp(min=0))
    sz = torch.where(gi == 0, qcz[:, 0] + toward, 1.0 + U(0, 1) * (D - 2.0))
    box(SWITCH, sx - 0.5, sx + 0.5, 0.0, 0.12, sz - 0.5, sz + 0.5, SWITCHM)
    w.update(box_lo=lo, box_hi=hi, box_on=on, box_mat=mat, crate_spawn=lo[:, CRATE].clone(),
             start_pos=torch.stack([qcx[:, 0] + U(-0.4, 0.4), torch.zeros_like(D), qcz[:, 0] + U(-0.4, 0.4)], -1),
             start_yaw=U(-math.pi, math.pi), room_x0=rx0, room_x1=rx1, depth=D, band=band, wall_h=wall_h, indoor=indoor,
             arena=torch.stack([torch.zeros_like(L), torch.zeros_like(L), L, D], -1),
             ceil_h=torch.where(indoor, wall_h, torch.full_like(wall_h, 1e3)))

    er = U(0.45, 0.75, 2)
    ex0 = px0 + core + er + 2 * BODY_R  # entity home zones keep a body width clear of every wall
    ex1 = rx1[:, 1:] - er - 2 * BODY_R
    br = U(0.22, 0.32, 2)
    bx1 = ex0[:, 0] + U(0, 1) * (ex1[:, 0] - ex0[:, 0])
    w.update(ball_r=br, ball_on=torch.stack([torch.ones_like(D, dtype=torch.bool), P(0.7)], 1),
             ball_spawn=torch.stack([torch.stack([qcx[:, 3] + 0.8, br[:, 0], qcz[:, 3] + 0.7], -1),
                                     torch.stack([bx1, br[:, 1], 1.0 + U(0, 1) * (D - 2.0)], -1)], 1))
    elo = torch.stack([ex0, er + 2 * BODY_R], -1)
    ehi = torch.stack([ex1, D[:, None] - er - 2 * BODY_R], -1)
    epos = elo + U(0, 1, 2, 2) * (ehi - elo)
    w.update(ent_on=P(0.8, 2) & (ex1 - ex0 > 1.0), ent_home_lo=elo, ent_home_hi=ehi,
             ent_pos0=torch.stack([epos[..., 0], torch.zeros_like(ex0), epos[..., 1]], -1), ent_yaw0=U(-math.pi, math.pi, 2),
             ent_r=er, ent_v=U(1.0, 2.5, 2), ent_lv=U(6.0, 10.0, 2), ent_tw=U(5, 10.99, 2).floor().long(),
             ent_tl=U(3, 6.99, 2).floor().long(), ent_tr=U(8, 20.99, 2).floor().long(), ent_sight=U(4.0, 9.0, 2), ent_range=U(2.0, 4.0, 2))

    def spot(j, zz):
        top = torch.where(band[:, j] == CHASM, 0.05, torch.where(ledge[:, j], h[:, j], 0.0))
        x = torch.where(band[:, j] == CHASM, (px0[:, j] + px1[:, j]) / 2,
                        torch.where(ledge[:, j], (qx0[:, j] + qx1[:, j]) / 2,
                                    torch.where(band[:, j] == GAP, (px0[:, j] + px1[:, j]) / 2, (ex0[:, j] + ex1[:, j]) / 2)))
        y = top + torch.where(band[:, j] == GAP, 0.9, 0.7)
        return torch.stack([x, y, torch.where(band[:, j] == CHASM, zb[:, j], zz)], -1)

    zc = 1.0 + U(0, 1, 3) * (D[:, None] - 2.0)
    w.update(col_on=torch.stack([P(0.9), ion[:, 0], ion[:, 1], P(0.9), P(0.9), P(0.9)], 1),
             col_pos=torch.stack([torch.stack([W0 / 2 + U(-0.3, 0.3), torch.full_like(D, 0.7), D / 2 + U(-0.3, 0.3)], -1),
                                  torch.stack([icx[:, 0], ih[:, 0] + 0.7, icz[:, 0]], -1),
                                  torch.stack([icx[:, 1], ih[:, 1] + 0.7, icz[:, 1]], -1),
                                  spot(0, zc[:, 0]), spot(1, zc[:, 1]),
                                  torch.stack([ex1[:, 1] - 0.5, torch.full_like(D, 0.7), zc[:, 2]], -1)], 1))

    # looks
    hb = U(0, 1)

    def col(hue, s0, s1, v0, v1, *s):
        return hsv(hue % 1.0, U(s0, s1, *s), U(v0, v1, *s))

    sw_col = col(U(0, 1), 0.75, 0.95, 0.8, 1.0)
    c1 = torch.stack([col(hb + U(-0.1, 0.1), 0.2, 0.7, 0.35, 0.75), col(hb + 0.5 + U(-0.15, 0.15), 0.1, 0.6, 0.4, 0.8),
                      col(hb + U(0.2, 0.35), 0.2, 0.7, 0.45, 0.85), col(U(0.05, 0.12), 0.4, 0.7, 0.45, 0.7), sw_col,
                      col(U(0.05, 0.14), 0.4, 0.75, 0.5, 0.8), sw_col * 0.4, col(hb + 0.5, 0.1, 0.5, 0.25, 0.45),
                      col(U(0, 1), 0.8, 1.0, 0.9, 1.0), col(U(0, 1), 0.0, 0.3, 0.45, 0.8), col(hb + U(0.2, 0.35), 0.2, 0.7, 0.45, 0.85)], 1)
    c2 = c1 * U(0.55, 0.85, N_MAT)[..., None]
    c2[:, HAZARD] = c1[:, HAZARD] * U(0.3, 0.6)[:, None]

    def fam(choices):
        t = torch.tensor(choices, device=dev)
        return t[torch.randint(0, len(choices), (m,), generator=gen, device=dev)]

    pf = fam([0, 1, 2, 3, 4])
    w.update(sw_col=sw_col, mat_c1=c1, mat_c2=c2, mat_sc=U(0.6, 1.8, N_MAT),
             mat_fam=torch.stack([fam([0, 2, 3, 4, 5]), fam([1, 3, 4, 5, 2]), pf, f(2).long(), f(6).long(), f(7).long(),
                                  f(8).long(), fam([1, 3, 4, 5]), f(9).long(), fam([0, 3, 4]), pf], 1))
    sky = torch.where(P(0.8)[:, None], col(U(0.52, 0.66), 0.25, 0.75, 0.65, 1.0), col(U(0, 1), 0.2, 0.6, 0.5, 0.95))
    sun = torch.stack([U(-1, 1), U(0.35, 1.0), U(-1, 1)], -1)
    w.update(sky_top=sky, sky_hor=sky * 0.5 + 0.5, sun=sun / sun.norm(dim=-1, keepdim=True), sun_k=U(0.45, 0.85),
             amb=U(0.4, 0.65), fog_k=U(0.004, 0.05),
             fog_col=torch.where(indoor[:, None], c1[:, CEIL] * 0.35, sky * 0.4 + 0.6), clouds=U(0.0, 0.8),
             col_col=col(U(0, 1), 0.6, 0.9, 0.95, 1.0), ball_col=col(U(0, 1, 2), 0.6, 0.95, 0.7, 1.0, 2),
             av_col=torch.stack([col(U(0, 1), 0.4, 0.9, 0.5, 0.95), col(U(0, 1), 0.6, 0.95, 0.6, 1.0),
                                 col(U(0.04, 0.1), 0.25, 0.5, 0.8, 1.0)], 1),
             ent_col=col(U(0, 1, 2), 0.6, 0.9, 0.45, 0.85, 2), ent_face=col(U(0, 1, 2), 0.0, 0.25, 0.85, 1.0, 2),
             hud_corner=torch.randint(0, 4, (m,), generator=gen, device=dev), hud_sc=U(0.8, 1.25),
             hud_col=col(U(0, 1), 0.7, 0.95, 0.8, 1.0), hud_seg=fam([1, 3, 4, 5, 8]).float(),
             pause_col=col(U(0, 1), 0.0, 0.8, 0.7, 1.0), pause_box=P(0.5), flash_col=col(U(-0.05, 0.05), 0.5, 0.9, 0.8, 1.0))
    return w
