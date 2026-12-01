import math

import torch

N_BOX, N_WED, N_PIT, N_COL, N_BALL, N_ENT, N_MAT = 19, 4, 2, 6, 2, 2, 11
GATE, BRIDGE, PLAT, ISLE, CRATE, SWITCH = 10, 11, 13, 15, 17, 18
GROUND, WALL, PLATM, BRIDGEM, GATEM, CRATEM, SWITCHM, PITM, HAZARD, CEIL, RAMP = range(N_MAT)
FLAT, CHASM, GAP, LEDGE, SLOPE, DROP = range(6)
BANDS = ("flat", "chasm+bridge", "gap", "ledge", "slope", "drop")
FUNCS = ("jump", "interact", "cam_left", "cam_right", "strafe_left", "strafe_right", "dash", "pause")
ABILITIES = ("turn", "walk", "jump", "interact", "dash", "strafe")
CAMS = ("first", "follow", "orbit")
BODY_R, BODY_H = 0.3, 1.5
DT = 0.1

# Every world is generate(params, seed), params in [0, 1]^d. Kinds: lin / log map [0, 1] onto [lo, hi]; count rounds down
# onto the integers lo..hi; flag is on at p >= lo; share splits [0, 1] as its text says. bh = body height (1.5 m),
# bw = body width (0.6 m), reach = this life's running jump length (walk speed x airtime). The seed only places things
# and picks looks; the seed-drawn ranges that remain are listed in SEED_ONLY.
PARAMS = (
    ("jump_h", 0.5, 1.2, "lin", "jump apex, bh"),
    ("jump_t", 0.22, 0.5, "lin", "time to the apex, s (gravity = 2 apex / t^2)"),
    ("jump_hold", 0.0, 0.7, "lin", "share of the apex lost by a tap: the rise is cut when the button is released"),
    ("walk_v", 2.0, 4.0, "lin", "run speed, bh/s"),
    ("dash", 1.2, 2.0, "lin", "dash speed multiplier"),
    ("accel", 0.03, 0.5, "log", "acceleration time constant, s"),
    ("ice", 0.05, 1.0, "log", "stopping time constant, s (ice at the top)"),
    ("traction", 20.0, 45.0, "lin", "steepest slope the body walks up, deg"),
    ("step", 0.1, 0.3, "lin", "step-up height, bh"),
    ("turn_slow", 3.0, 12.0, "lin", "tank turn rate on the inner stick ring, deg/tick"),
    ("turn_fast", 12.0, 30.0, "lin", "tank turn rate on the outer ring and on camera buttons, deg/tick"),
    ("turn_lag", 0.0, 0.3, "lin", "turn inertia time constant, s"),
    ("face_v", 180.0, 900.0, "lin", "camera-relative control: avatar turn rate toward the stick (it accelerates once facing), deg/s"),
    ("fall_hurt", 1.5, 3.0, "lin", "falls longer than this hurt, in jump heights; twice as long kills"),
    ("can_turn", 0.15, 1.0, "flag", "look/turn ability (camera buttons, tank turning)"),
    ("can_walk", 0.15, 1.0, "flag", "walk ability (stick translation)"),
    ("can_jump", 0.15, 1.0, "flag", "jump ability"),
    ("can_interact", 0.15, 1.0, "flag", "grab / throw / strike ability"),
    ("can_dash", 0.15, 1.0, "flag", "dash ability"),
    ("can_strafe", 0.15, 1.0, "flag", "strafe buttons; a switched-off ability leaves its buttons dead (with 9 buttons, 1 is dead when all are on)"),
    ("latency", 0, 3, "count", "input latency, ticks"),
    ("tank", 0.5, 1.0, "flag", "tank / FPS control (the stick turns the body) instead of camera-relative"),
    ("stick_rot", -180.0, 180.0, "lin", "secret rotation of the stick, deg"),
    ("mirror", 0.5, 1.0, "flag", "secret mirror of the stick"),
    ("cam", 0.0, 1.0, "share", "camera: first person below 0.4, follow below 0.75, orbit above"),
    ("fov", 45.0, 100.0, "lin", "vertical field of view, deg"),
    ("cam_dist", 1.5, 3.5, "lin", "third-person camera distance, bh"),
    ("cam_height", 0.2, 1.4, "lin", "third-person camera height over the pivot, bh"),
    ("fp_pitch", -30.0, 5.0, "lin", "first-person pitch, deg"),
    ("eye", 0.8, 1.07, "lin", "first-person eye height, bh"),
    ("follow_rate", 0.03, 0.4, "log", "follow camera: share of the yaw gap closed per tick while the body moves"),
    ("cam_step", 0.0, 90.0, "lin", "third-person camera turn per button press, deg; below 10 it turns continuously while held"),
    ("ep_len", 48.0, 36000.0, "log", "world lifetime, ticks (10 Hz)"),
    ("lives", 0.0, 1.0, "share", "below 0.25 no lives counter; above, 1-7 lives on the HUD, and losing the last regenerates the world"),
    ("band1", 0.0, 1.0, "share", "room-1 obstacle: fifths = gap, chasm+bridge, ledge, slope, drop"),
    ("band2", 0.0, 1.0, "share", "room-2 obstacle, same fifths"),
    ("gap", 0.0, 1.6, "lin", "gap width, reach (0 = no gap)"),
    ("ledge", 0.0, 1.8, "lin", "ledge height, jump heights (0 = no ledge)"),
    ("slope", 0.3, 1.8, "lin", "slope angle up to a plateau out of jump reach, traction limits"),
    ("bridge", 1.0, 6.0, "lin", "bridge width over the chasm, bw"),
    ("drop", 0.0, 1.0, "share", "trench depth, log-spaced from 0.25 bh to 1.2 x the lethal fall"),
    ("detour", 0.5, 1.0, "flag", "a detour lane beside every obstacle (always there when the obstacle is past this body's limit)"),
    ("switch_far", 0.0, 1.0, "lin", "room-0 switch: 0 beside the start, 1 half the room's perimeter away"),
    ("entities", 0, 2, "count", "telegraphed entities"),
    ("ent_speed", 0.2, 1.0, "lin", "entity patrol and pursuit speed, walk speeds"),
    ("windup", 0.3, 1.5, "lin", "entity telegraph before a lunge, s"),
    ("lunge", 1.0, 2.5, "lin", "entity lunge speed, walk speeds"),
    ("balls", 0, 2, "count", "throwable balls"),
    ("indoor", 0.55, 1.0, "flag", "ceiling instead of sky"),
    ("bright", 0.3, 0.75, "lin", "ambient light"),
    ("fog", 0.004, 0.06, "log", "fog density, 1/m"),
    ("tex_scale", 0.6, 1.8, "lin", "texture frequency, 1/m"),
)
NAMES = tuple(p[0] for p in PARAMS)
IDX = {k: i for i, k in enumerate(NAMES)}
SEED_ONLY = ("room sizes, wall thickness and height, doorway widths and positions, run-up and after-band space, lane width and side",
             "room-0 islands and crate sizes and heights; positions of start, switch, balls, collectibles, entity homes",
             "push_k 0.5-1, pit damage 0.25-1, entity damage 0.2-0.45, throw speed 5-9 and lift 2-4.5 m/s, gate sinking 0.8-2 s",
             "entity size 0.45-0.75 m, lunge 3-6 ticks, recovery 8-20 ticks, sight 4-9 m, range 2-4 m; ball size 0.22-0.32 m",
             "button permutation, start yaw (toward the room centre +-57 deg), palettes, texture families, sun, sky, clouds, HUD style")


def decode(p):
    out = {}
    for i, (k, lo, hi, kind, _) in enumerate(PARAMS):
        x = p[:, i].clamp(0, 1)
        out[k] = {"lin": lambda: lo + (hi - lo) * x, "log": lambda: lo * (hi / lo) ** x, "flag": lambda: x >= lo,
                  "count": lambda: (lo + x * (hi - lo + 0.999)).floor().long(), "share": lambda: x}[kind]()
    return out


def _h32(x):
    x = (x * 747796405 + 2891336453) & 0xFFFFFFFF
    x = ((torch.bitwise_right_shift(x, torch.bitwise_right_shift(x, 28) + 4) ^ x) * 277803737) & 0xFFFFFFFF
    return torch.bitwise_right_shift(x, 22) ^ x


class Draws:
    # counter hash per world: the k-th number of a world depends on its seed alone, never on the batch it is made in;
    # all numbers come from one hashed pool, handed out in order
    def __init__(self, seeds, stream=0, pool=640):
        s = seeds.long()
        self.key = _h32(_h32((s & 0xFFFFFFFF) ^ stream) ^ (torch.bitwise_right_shift(s, 32) & 0xFFFFFFFF))
        h = _h32(self.key[:, None] ^ _h32(torch.arange(pool, device=s.device))[None])
        self.pool, self.k = torch.bitwise_right_shift(h, 8).float() / 16777216.0, 0

    def __call__(self, *shape):
        n = math.prod(shape)
        assert self.k + n <= self.pool.shape[1]
        self.k += n
        return self.pool[:, self.k - n:self.k].reshape(-1, *shape)


def default_params(seeds):
    return Draws(seeds, stream=0x5EED)(len(PARAMS))


def hsv(h, s, v):
    k = (torch.stack([5 + h * 6, 3 + h * 6, 1 + h * 6], -1)) % 6
    return v[..., None] * (1 - s[..., None] * torch.minimum(k, 4 - k).clamp(0, 1))


def generate(params, seeds, nb, dev):
    m, q, R = params.shape[0], decode(params), Draws(seeds)

    def U(lo, hi, *s):
        return R(*s) * (hi - lo) + lo

    def P(p, *s):
        return R(*s) < p

    def f(a):
        return torch.as_tensor(a, dtype=torch.float32, device=dev).expand(m)

    w = dict(params=params.clone(), seed=seeds.clone())
    jh, ta, v = q["jump_h"] * BODY_H, q["jump_t"], q["walk_v"] * BODY_H
    g, jv = 2 * jh / ta ** 2, 2 * jh / ta
    can = torch.stack([q["can_" + a] for a in ABILITIES], 1)
    trac, step = torch.deg2rad(q["traction"]), q["step"] * BODY_H
    hurt = q["fall_hurt"] * jh
    w.update(grav=g, jump_h=jh, jump_v=jv, jump_tap=1 - q["jump_hold"], move_v=v, dash_mul=q["dash"], tau_acc=q["accel"],
             tau_stop=q["ice"], traction=trac, step_h=step, turn_slow=torch.deg2rad(q["turn_slow"]), turn_fast=torch.deg2rad(q["turn_fast"]),
             turn_tau=q["turn_lag"], face_v=torch.deg2rad(q["face_v"]), hurt_h=hurt, can=can, latency=q["latency"],
             fn_on=torch.stack([can[:, 2], can[:, 3], can[:, 0], can[:, 0], can[:, 5], can[:, 5], can[:, 4], torch.ones_like(can[:, 0])], 1),
             push_k=U(0.5, 1.0), dmg_ent=U(0.2, 0.45), throw_v=U(5.0, 9.0), throw_up=U(2.0, 4.5), gate_t=U(0.8, 2.0),
             ep_len=q["ep_len"].round().long(), lives=torch.where(q["lives"] < 0.25, 0, 1 + ((q["lives"] - 0.25) / 0.75 * 6.999).floor()).long())
    c = q["cam"]
    w.update(cam_kind=(c >= 0.4).long() + (c >= 0.75).long(), ctrl_mode=q["tank"].long(), stick_rot=torch.deg2rad(q["stick_rot"]),
             mirror=torch.where(q["mirror"], -1.0, 1.0), btn_fn=R(nb).argsort(1)[:, :len(FUNCS)], focal=1 / torch.tan(torch.deg2rad(q["fov"]) / 2),
             eye_h=q["eye"] * BODY_H, cam_dist=q["cam_dist"] * BODY_H, cam_h=q["cam_height"] * BODY_H, cam_pitch=torch.deg2rad(q["fp_pitch"]),
             follow=q["follow_rate"], cam_step=torch.where(q["cam_step"] < 10, 0.0, torch.deg2rad(q["cam_step"])))

    # rooms 0 | 1 | 2 along +x; rooms 1 and 2 each carry one obstacle sized from this life's limits, on both sides of them
    kind = (params[:, [IDX["band1"], IDX["band2"]]].clamp(0, 1) * 5).floor().clamp(max=4).long()
    reach = (v * 2 * ta)[:, None]
    # what this body is sure to manage at 10 Hz: a top under 0.9 of its second-highest jump tick (above it for two ticks; the
    # 0.9 covers slow acceleration from a standstill in a trench), and a gap crossed in all but one of its airborne ticks at
    # 0.85 of top speed (what a 2.4 m run-up reaches at the slowest acceleration); probed in play at 0.8 and 0.95 of these
    tk = torch.arange(1, 32, device=dev) * DT
    h2 = (jv[:, None] * tk - 0.5 * g[:, None] * tk ** 2).topk(2, dim=1).values[:, 1]
    reach_eff = torch.where(can[:, 2], 0.85 * v * torch.where(can[:, 4], q["dash"], 1.0) * DT * ((2 * ta / DT + 1e-4).floor() - 1), 0.0)[:, None]
    climb = torch.where(can[:, 2], 0.9 * (h2 - 0.02), step)[:, None]
    climb_out = torch.where(can[:, 2], 0.8 * (h2 - 0.02), step)[:, None]  # out of a trench, with less run-up
    wg = (q["gap"][:, None] * reach).expand(m, 2)
    hl = (q["ledge"] * jh)[:, None].expand(m, 2)
    th = (q["slope"] * trac).clamp(max=1.35)[:, None].expand(m, 2)
    dd = (0.25 * BODY_H * (2.4 * hurt / (0.25 * BODY_H)) ** q["drop"])[:, None].expand(m, 2)
    band = torch.stack([torch.where(wg > 0.05, GAP, FLAT), torch.full_like(kind, CHASM), torch.where(hl > 0.03, LEDGE, FLAT),
                        torch.full_like(kind, SLOPE), torch.full_like(kind, DROP)], -1).gather(-1, kind[..., None]).squeeze(-1)
    # a slope also needs the plateau's lip within a step of the slope under the body's centre, a body radius short of the lip
    steep = (th > trac[:, None] - 0.02) | (th.tan() * BODY_R > step[:, None] - 0.01)
    beyond = ((band == GAP) & (wg > reach_eff)) | ((band == LEDGE) & (hl > climb)) | ((band == SLOPE) & steep) \
        | ((band == DROP) & (dd > climb_out))
    lane = (band != FLAT) & (beyond | q["detour"][:, None])
    pit_b, plat = (band == GAP) | (band == CHASM) | (band == DROP), (band == LEDGE) | (band == SLOPE)
    H = (jh + step + 0.25)[:, None].expand(m, 2)
    lw_ = torch.where(band == SLOPE, H / th.tan(), torch.zeros_like(H))
    pw = U(2.0, 4.0, 2)
    e_pit = torch.where(band == GAP, wg, torch.where(band == CHASM, (1.15 * v * q["dash"] * 2 * ta + 0.6).clamp(min=2.5)[:, None],
                                                     (v * q["dash"] * 2 * ta)[:, None] * 1.2 + 1.5))
    core = torch.where(pit_b, e_pit, torch.where(plat, lw_ + pw, torch.zeros_like(pw)))
    m_in = torch.where(band == GAP, U(2.4, 3.2, 2), U(1.6, 2.6, 2))
    er = U(0.45, 0.75, 2)
    width = torch.where(band == FLAT, U(5.0, 8.0, 2), m_in + core + U(2.4, 4.0, 2)) + 2 * er + 4 * BODY_R  # room for an entity's home
    W0, D = U(6.5, 9.5), U(7.0, 11.0)
    thick = torch.where(P(0.35, 2), U(1.5, 4.0, 2), U(0.5, 0.7, 2))
    wx0 = torch.stack([W0, W0 + thick[:, 0] + width[:, 0]], 1)
    wx1 = wx0 + thick
    rx0 = torch.stack([torch.zeros_like(W0), wx1[:, 0], wx1[:, 1]], 1)
    rx1 = torch.stack([W0, wx0[:, 1], wx1[:, 1] + width[:, 1]], 1)
    L, rs = rx1[:, 2], rx0[:, 1:]
    lwid, side = U(1.6, 2.4, 2), P(0.5, 2)
    zl = torch.where(lane & side, lwid, torch.zeros_like(lwid))
    zh = torch.where(lane & ~side, D[:, None] - lwid, D[:, None].expand(m, 2))

    wd = U(1.4, 2.4, 2)
    dz = 0.3 + U(0, 1, 2) * (D[:, None] - wd - 0.6)
    crate_h = U(0.45, 0.75) * jh
    dh = (crate_h + BODY_H + 0.35).clamp(min=2.4)[:, None] + U(0.0, 0.5, 2)
    indoor = q["indoor"]
    top = torch.maximum(torch.maximum(dh.amax(1) + 0.6, 2 * jh + 1.6), torch.where(plat, torch.maximum(H, hl), 0.0).amax(1) + jh + 0.6)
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
    px1 = px0 + torch.where(pit_b, e_pit, torch.zeros_like(e_pit))
    wb = torch.minimum(q["bridge"][:, None] * 2 * BODY_R, zh - zl - 1.6)
    zb = zl + wb / 2 + 0.8 + U(0, 1, 2) * (zh - zl - wb - 1.6).clamp(min=0)  # beside the bridge the chasm is wider than a body
    qx0 = px0 + lw_
    for j in range(2):
        box(BRIDGE + j, px0[:, j] - 0.3, px1[:, j] + 0.3, -0.3, 0.05, zb[:, j] - wb[:, j] / 2, zb[:, j] + wb[:, j] / 2, BRIDGEM, band[:, j] == CHASM)
        box(PLAT + j, qx0[:, j], qx0[:, j] + pw[:, j], 0.0, torch.where(band[:, j] == SLOPE, H[:, j], hl[:, j]), zl[:, j], zh[:, j], PLATM, plat[:, j])
    wlo = torch.zeros(m, N_WED, 3, device=dev)
    whi = torch.zeros(m, N_WED, 3, device=dev)
    for j in range(2):
        wlo[:, 2 * j] = torch.stack([px0[:, j], torch.zeros_like(D), zl[:, j]], -1)
        whi[:, 2 * j] = torch.stack([qx0[:, j], H[:, j], zh[:, j]], -1)
        wlo[:, 2 * j + 1], whi[:, 2 * j + 1] = wlo[:, 2 * j], whi[:, 2 * j]
    off = torch.zeros_like(gi, dtype=torch.bool)
    haz = pit_b & ((band != DROP) | beyond)  # a pit the body cannot climb out of has a hazard floor and respawns it
    w.update(wed_lo=wlo, wed_hi=whi, wed_on=torch.stack([band[:, 0] == SLOPE, off, band[:, 1] == SLOPE, off], 1),
             pit_lo=torch.stack([px0, zl], -1), pit_hi=torch.stack([px1, zh], -1), pit_on=pit_b, pit_haz=haz,
             pit_d=torch.where(band == DROP, dd, U(2.5, 4.5, 2)),
             pit_dmg=torch.where(band == DROP, ((dd - hurt[:, None]) / hurt[:, None]).clamp(0, 1), U(0.25, 1.0)[:, None].expand(m, 2)),
             band=band, beyond=beyond, lane=lane)

    # room 0: start, islands, crate and ball each in their own quadrant; the switch for door 0 on a strip along the walls
    perm = R(4).argsort(1)
    qcx = W0[:, None] * (0.25 + 0.5 * (perm % 2))
    qcz = D[:, None] * (0.25 + 0.5 * (perm // 2))
    ihs = U(0.6, 1.0, 2, 2)
    icx = torch.minimum(torch.maximum(qcx[:, 1:3], 1.2 + ihs[..., 0]), W0[:, None] - 1.2 - ihs[..., 0])
    icz = torch.minimum(torch.maximum(qcz[:, 1:3], 1.2 + ihs[..., 1]), D[:, None] - 1.2 - ihs[..., 1])
    i1 = torch.where(P(0.5), U(0.5, 0.9) * step, step + 0.1 + U(0, 1) * (0.75 * jh - step - 0.1).clamp(min=0))
    i2 = jh + 0.15 + U(0, 1) * (crate_h - 0.3 * jh - 0.15).clamp(min=0)
    ion = torch.stack([P(0.85), P(0.5) & (crate_h - 0.3 * jh > 0.1)], 1)
    ih = torch.stack([i1, i2], 1)
    for j in range(2):
        box(ISLE + j, icx[:, j] - ihs[:, j, 0], icx[:, j] + ihs[:, j, 0], 0.0, ih[:, j], icz[:, j] - ihs[:, j, 1], icz[:, j] + ihs[:, j, 1], PLATM, ion[:, j])
    chs = U(0.4, 0.65)
    ccx = torch.minimum(torch.maximum(qcx[:, 3] - 0.5, 1.4 + chs), W0 - 1.4 - chs)
    ccz = torch.minimum(torch.maximum(qcz[:, 3] - 0.5, 1.4 + chs), D - 1.4 - chs)
    box(CRATE, ccx - chs, ccx + chs, 0.0, crate_h, ccz - chs, ccz + chs, CRATEM)
    st = torch.stack([qcx[:, 0] + U(-0.3, 0.3), torch.zeros_like(D), qcz[:, 0] + U(-0.3, 0.3)], -1)
    a, b = W0 - 1.3, D - 1.3
    per = 2 * (a + b)
    ex, ez = (st[:, 0] - 0.65).clamp(min=0), (st[:, 2] - 0.65).clamp(min=0)
    ex, ez = torch.minimum(ex, a), torch.minimum(ez, b)
    near = torch.stack([ez, a - ex, b - ez, ex], 1).argmin(1)
    s0 = torch.stack([ex, a + ez, 2 * a + b - ex, per - ez], 1).gather(1, near[:, None]).squeeze(1)
    s = (s0 + q["switch_far"] * per / 2) % per
    zero = torch.zeros_like(s)
    px_ = torch.where(s < a, s, torch.where(s < a + b, a, torch.where(s < 2 * a + b, 2 * a + b - s, zero))) + 0.65
    pz_ = torch.where(s < a, zero, torch.where(s < a + b, s - a, torch.where(s < 2 * a + b, b, per - s))) + 0.65
    # a door-1 switch lies past band 1, so no one-way obstacle can strand the body between the switch and its gate
    bend = rs[:, 0] + m_in[:, 0] + core[:, 0]
    sx = torch.where(gi == 0, px_, bend + 0.9 + U(0, 1) * (wx0[:, 1] - bend - 2.0).clamp(min=0))
    sz = torch.where(gi == 0, pz_, 1.0 + U(0, 1) * (D - 2.0))
    box(SWITCH, sx - 0.5, sx + 0.5, 0.0, 0.12, sz - 0.5, sz + 0.5, SWITCHM)
    cen = torch.stack([W0 / 2, D / 2], -1) - st[:, ::2]
    w.update(box_lo=lo, box_hi=hi, box_on=on, box_mat=mat, crate_spawn=lo[:, CRATE].clone(), start_pos=st,
             start_yaw=torch.atan2(cen[:, 0], cen[:, 1]) + U(-1.0, 1.0), room_x0=rx0, room_x1=rx1, depth=D, wall_h=wall_h, indoor=indoor,
             arena=torch.stack([torch.zeros_like(L), torch.zeros_like(L), L, D], -1), ceil_h=torch.where(indoor, wall_h, torch.full_like(wall_h, 1e3)))

    ex0 = px0 + core + er + 2 * BODY_R  # entity home zones keep a body width clear of every wall
    ex1 = rx1[:, 1:] - er - 2 * BODY_R
    br = U(0.22, 0.32, 2)
    bx1 = ex0[:, 0] + U(0, 1) * (ex1[:, 0] - ex0[:, 0])
    nball = q["balls"]
    bx0 = ccx + torch.where(ccx < W0 / 2, 1.0, -1.0) * (chs + 0.6)
    w.update(ball_r=br, ball_on=torch.stack([nball >= 1, nball >= 2], 1),
             ball_spawn=torch.stack([torch.stack([bx0, br[:, 0], ccz], -1), torch.stack([bx1, br[:, 1], 1.0 + U(0, 1) * (D - 2.0)], -1)], 1))
    elo = torch.stack([ex0, er + 2 * BODY_R], -1)
    ehi = torch.stack([ex1, D[:, None] - er - 2 * BODY_R], -1)
    epos = elo + U(0, 1, 2, 2) * (ehi - elo)
    w.update(ent_on=(q["entities"][:, None] > torch.arange(N_ENT, device=dev)) & (ex1 - ex0 > 1.0), ent_home_lo=elo, ent_home_hi=ehi,
             ent_pos0=torch.stack([epos[..., 0], torch.zeros_like(ex0), epos[..., 1]], -1), ent_yaw0=U(-math.pi, math.pi, 2),
             ent_r=er, ent_v=(q["ent_speed"] * v)[:, None].expand(m, 2), ent_lv=(q["lunge"] * v)[:, None].expand(m, 2),
             ent_tw=(q["windup"] / DT).round().long()[:, None].expand(m, 2), ent_tl=U(3, 6.99, 2).floor().long(),
             ent_tr=U(8, 20.99, 2).floor().long(), ent_sight=U(4.0, 9.0, 2), ent_range=U(2.0, 4.0, 2))

    def spot(j, zz):
        bj = band[:, j]
        x = torch.where(pit_b[:, j], (px0[:, j] + px1[:, j]) / 2, torch.where(plat[:, j], qx0[:, j] + pw[:, j] / 2, (ex0[:, j] + ex1[:, j]) / 2))
        y = torch.where(bj == CHASM, 0.75, torch.where(plat[:, j], torch.where(bj == SLOPE, H[:, j], hl[:, j]) + 0.7,
                        torch.where((bj == DROP) & ~haz[:, j], 0.7 - dd[:, j], 0.9)))
        return torch.stack([x, y, torch.where(bj == CHASM, zb[:, j], zl[:, j] + 0.6 + zz * (zh[:, j] - zl[:, j] - 1.2).clamp(min=0))], -1)

    zc = U(0, 1, 3)
    w.update(col_on=torch.stack([P(0.9), ion[:, 0], ion[:, 1], P(0.9), P(0.9), P(0.9)], 1),
             col_pos=torch.stack([torch.stack([W0 / 2 + U(-0.3, 0.3), torch.full_like(D, 0.7), D / 2 + U(-0.3, 0.3)], -1),
                                  torch.stack([icx[:, 0], ih[:, 0] + 0.7, icz[:, 0]], -1),
                                  torch.stack([icx[:, 1], ih[:, 1] + 0.7, icz[:, 1]], -1),
                                  spot(0, zc[:, 0]), spot(1, zc[:, 1]),
                                  torch.stack([ex1[:, 1] - 0.5, torch.full_like(D, 0.7), 1.0 + zc[:, 2] * (D - 2.0)], -1)], 1))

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
        return t[(R() * len(choices)).long().clamp(max=len(choices) - 1)]

    w.update(sw_col=sw_col, mat_c1=c1, mat_c2=c2, mat_sc=q["tex_scale"][:, None] * U(0.75, 1.33, N_MAT),
             mat_fam=torch.stack([fam([0, 2, 3, 4, 5]), fam([1, 3, 4, 5, 2]), fam([0, 1, 2, 3, 4]), f(2).long(), f(6).long(), f(7).long(),
                                  f(8).long(), fam([1, 3, 4, 5]), f(9).long(), fam([0, 3, 4]), fam([0, 1, 2, 3, 4])], 1))
    sky = torch.where(P(0.8)[:, None], col(U(0.52, 0.66), 0.25, 0.75, 0.65, 1.0), col(U(0, 1), 0.2, 0.6, 0.5, 0.95))
    sun = torch.stack([U(-1, 1), U(0.35, 1.0), U(-1, 1)], -1)
    w.update(sky_top=sky, sky_hor=sky * 0.5 + 0.5, sun=sun / sun.norm(dim=-1, keepdim=True), sun_k=U(0.45, 0.85),
             amb=q["bright"], fog_k=q["fog"],
             fog_col=torch.where(indoor[:, None], c1[:, CEIL] * 0.35, sky * 0.4 + 0.6), clouds=U(0.0, 0.8),
             col_col=col(U(0, 1), 0.6, 0.9, 0.95, 1.0), ball_col=col(U(0, 1, 2), 0.6, 0.95, 0.7, 1.0, 2),
             av_col=torch.stack([col(U(0, 1), 0.4, 0.9, 0.5, 0.95), col(U(0, 1), 0.6, 0.95, 0.6, 1.0),
                                 col(U(0.04, 0.1), 0.25, 0.5, 0.8, 1.0)], 1),
             ent_col=col(U(0, 1, 2), 0.6, 0.9, 0.45, 0.85, 2), ent_face=col(U(0, 1, 2), 0.0, 0.25, 0.85, 1.0, 2),
             hud_corner=(R() * 4).long().clamp(max=3), hud_sc=U(0.8, 1.25),
             hud_col=col(U(0, 1), 0.7, 0.95, 0.8, 1.0), hud_seg=fam([1, 3, 4, 5, 8]).float(),
             pause_col=col(U(0, 1), 0.0, 0.8, 0.7, 1.0), pause_box=P(0.5), flash_col=col(U(-0.05, 0.05), 0.5, 0.9, 0.8, 1.0))
    return w
