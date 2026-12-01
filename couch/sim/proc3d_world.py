import math

import torch

N_BOX, N_WED, N_PIT, N_COL, N_BALL, N_ENT, N_MAT = 31, 4, 2, 6, 2, 2, 14
GATE, BRIDGE, PLAT, ISLE, CRATE, SWITCH, FEN, CON, OCC = 10, 11, 13, 15, 17, 18, 19, 22, 26
SW = (18, 28, 29, 30)  # switch plates; the first is the foundation's
N_FEN, N_CON, N_OCC, N_LOOK, N_MOB, N_MOV, N_TRIAL = 3, 4, 2, 6, 4, 2, 8
GROUND, WALL, PLATM, BRIDGEM, GATEM, CRATEM, SWITCHM, PITM, HAZARD, CEIL, RAMP, FENCE, GLASS, MARK = range(N_MAT)
SEE = (FENCE, GLASS)  # see-through materials; generate() never makes GLASS (test scenes only)
FLAT, CHASM, GAP, LEDGE, SLOPE, DROP = range(6)
BANDS = ("flat", "chasm+bridge", "gap", "ledge", "slope", "drop")
FUNCS = ("jump", "interact", "cam_left", "cam_right", "strafe_left", "strafe_right", "dash", "pause")
ABILITIES = ("turn", "walk", "jump", "interact", "dash", "strafe")
CAMS = ("first", "follow", "orbit")
BODY_R, BODY_H = 0.3, 1.5
DT = 0.1
INF, FADE = 1e4, 5
JUMP, INTERACT, CAM_L, CAM_R, STRAFE_L, STRAFE_R, DASH, PAUSE = range(len(FUNCS))
PATROL, WIND, LUNGE, RECOVER, DISABLED = range(5)
EVENTS = ("hurt", "fall", "death", "respawn", "pickup", "switch", "disable", "pause", "grab", "throw", "push", "jump", "open", "tag", "title", "dialog")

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
    # nursery and game layer; each one's 0 is its simplest form (all at 0 except rooms = 1 gives the foundation's world)
    ("rooms", 1, 3, "count", "rooms in a row; 1 is the crib (one room, its doorway sealed)"),
    ("fixed_cam", 0.75, 1.0, "flag", "fixed camera high in a corner of the body's room, aimed at the room's centre (overrides cam)"),
    ("lookalikes", 0, 6, "count", "look-alikes of the body in room 0 (colour within 5%), moved by pads replayed from other worlds"),
    ("mobiles", 0, 2, "count", "mobiles in room 0 that orbit, bob or light up only while one secret button is held or with the stick"),
    ("decoys", 0, 2, "count", "decoy mobiles: the same, driven by another world's pad"),
    ("movers", 0, 2, "count", "harmless balls rolling back and forth behind an occluder in room 0"),
    ("containers", 0, 3, "count", "boxes in room 0 that sink into the floor when touched, showing what is inside"),
    ("fences", 0, 3, "count", "see-through fences in room 0"),
    ("chaser", 0.5, 1.0, "flag", "entity 0 chases: it finds its way around obstacles to the body and tags it"),
    ("blind", 0.0, 150.0, "lin", "half-angle of a guard's blind sector behind it, deg (0 = it sees all around)"),
    ("weak", 0.0, 1.0, "share", "entities' weak side, quarters: back or a thrown object, side, top (land on it), thrown object only"),
    ("cue", 0.0, 1.0, "share", "wind-up cue, quarters: colour flash, rearing up, glow ring on the floor, shake"),
    ("switches", 1, 4, "count", "switch plates for the gate"),
    ("rule", 0.0, 1.0, "share", "switch rule, quarters: one plate is the cause, any plate, all plates, all lit at once (each stays lit 2-6 s)"),
    ("title", 0.75, 1.0, "flag", "a title screen that waits for one secret button"),
    ("dialog", 0.0, 3.0, "lin", "dialog boxes of random glyphs per minute; play freezes until a secret button is pressed"),
    ("path", 0.4, 1.0, "flag", "a path texture on the floor from the start through the doorways"),
    ("cue_lie", 0.85, 1.0, "flag", "cues decorrelated: the path runs to dead ends and collectibles neither shine nor bob"),
)
NAMES = tuple(p[0] for p in PARAMS)
IDX = {k: i for i, k in enumerate(NAMES)}
SEED_ONLY = ("room sizes, wall thickness and height, doorway widths and positions, run-up and after-band space, lane width and side",
             "room-0 islands and crate sizes and heights; positions of start, switch, balls, collectibles, entity homes",
             "push_k 0.5-1, pit damage 0.25-1, entity damage 0.2-0.45, throw speed 5-9 and lift 2-4.5 m/s, gate sinking 0.8-2 s",
             "entity size 0.45-0.75 m, lunge 3-6 ticks, recovery 8-20 ticks, sight 4-9 m, range 2-4 m; ball size 0.22-0.32 m",
             "button permutation, start yaw (toward the room centre +-57 deg), palettes, texture families, sun, sky, clouds, HUD style",
             "nursery: places and sizes of fences 1.2-3 m, containers 0.5-0.6 m, occluders 1.2-2 m wide; mover speed 0.6-1.6 m/s; mobile kinds "
             "and inputs; look-alike spawns; dialog and title buttons; timed-switch hold 2-6 s; the cause plate")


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
    w["lim"] = torch.stack([reach_eff[:, 0], climb[:, 0], trac], 1)  # what this body is sure to manage: gap, ledge, slope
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
    c2 = c1 * U(0.55, 0.85, 11)[..., None]
    c2[:, HAZARD] = c1[:, HAZARD] * U(0.3, 0.6)[:, None]

    def fam(choices):
        t = torch.tensor(choices, device=dev)
        return t[(R() * len(choices)).long().clamp(max=len(choices) - 1)]

    w.update(sw_col=sw_col, mat_c1=c1, mat_c2=c2, mat_sc=q["tex_scale"][:, None] * U(0.75, 1.33, 11),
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
    nursery(w, q, seeds, nb, dev, m)
    return w


def nursery(w, q, seeds, nb, dev, m):
    # drawn from their own stream, so the foundation's worlds keep every number they had
    R = Draws(seeds, stream=0xC21B)

    def U(lo, hi, *s):
        return R(*s) * (hi - lo) + lo

    lo, hi, on, mat = w["box_lo"], w["box_hi"], w["box_on"], w["box_mat"]
    W0, D, st, rooms = w["room_x1"][:, 0], w["depth"], w["start_pos"], q["rooms"]
    zero = torch.zeros_like(D)
    c1 = torch.stack([hsv(U(0, 1), U(0.1, 0.4), U(0.75, 0.95)), hsv(U(0.45, 0.6), U(0.05, 0.2), U(0.8, 1.0)),
                      hsv(U(0, 1), U(0.7, 0.95), U(0.75, 1.0))], 1)
    w["mat_c1"] = torch.cat([w["mat_c1"], c1], 1)
    w["mat_c2"] = torch.cat([w["mat_c2"], c1 * U(0.55, 0.85, 3)[..., None]], 1)
    w["mat_sc"] = torch.cat([w["mat_sc"], q["tex_scale"][:, None] * U(0.75, 1.33, 3)], 1)
    w["mat_fam"] = torch.cat([w["mat_fam"], torch.tensor([4, 0, 0], device=dev).expand(m, 3)], 1)
    # rooms: a doorway is sealed by bringing its lintel down to the floor
    lo[:, 6, 1] = torch.where(rooms < 2, 0.0, lo[:, 6, 1])
    lo[:, 9, 1] = torch.where(rooms < 3, 0.0, lo[:, 9, 1])
    w["ent_on"] = w["ent_on"] & torch.stack([rooms >= 2, rooms >= 3], 1)
    w["col_on"] = w["col_on"] & torch.stack([rooms > 0, rooms > 0, rooms > 0, rooms >= 2, rooms >= 3, rooms >= 3], 1)
    w["ball_on"] = w["ball_on"] & torch.stack([rooms > 0, rooms >= 2], 1)
    w["cam_kind"] = torch.where(q["fixed_cam"], 3, w["cam_kind"])
    w["cam_corner"] = (R(2) < 0.5).long()

    # switch plates: the extras sit along room 0's wall strip (door-0 gate) or in z bands past band 1 (door-1 gate)
    nsw = q["switches"]
    sx, sz = (lo[:, SWITCH, 0] + hi[:, SWITCH, 0]) / 2, (lo[:, SWITCH, 2] + hi[:, SWITCH, 2]) / 2
    a, b = W0 - 1.3, D - 1.3
    per = 2 * (a + b)
    px, pz = sx - 0.65, sz - 0.65
    s0 = torch.where(pz < 1e-3, px, torch.where((px - a).abs() < 1e-3, a + pz, torch.where((pz - b).abs() < 1e-3, 2 * a + b - px, per - pz)))
    for k in range(1, 4):
        s = (s0 + k * per / 4) % per
        x0 = torch.where(s < a, s, torch.where(s < a + b, a, torch.where(s < 2 * a + b, 2 * a + b - s, zero))) + 0.65
        z0 = torch.where(s < a, zero, torch.where(s < a + b, s - a, torch.where(s < 2 * a + b, b, per - s))) + 0.65
        z1 = 1.0 + ((sz - 1.0) + k * (D - 2.0) / 4) % (D - 2.0)
        x, z = torch.where(w["gate_door"] == 0, x0, sx), torch.where(w["gate_door"] == 0, z0, z1)
        lo[:, SW[k]] = torch.stack([x - 0.5, zero, z - 0.5], -1)
        hi[:, SW[k]] = torch.stack([x + 0.5, zero + 0.12, z + 0.5], -1)
        on[:, SW[k]], mat[:, SW[k]] = nsw > k, SWITCHM
    w.update(n_sw=nsw, sw_rule=(q["rule"] * 4).floor().clamp(max=3).long(), sw_cause=(R() * nsw).floor().long().clamp(max=3),
             sw_hold=U(20, 60).round().long(), gate_has=on[:, GATE].clone(), gate_open_t=torch.full_like(nsw, 10 ** 9))

    # room 0's nursery objects, each placed where it overlaps no box (with a body width to spare) and keeps off the start;
    # the overlap search is skipped when no world in the call wants that kind (the same numbers are drawn either way)
    busy = torch.stack([q["movers"].max(), q["containers"].max(), q["fences"].max(), q["lookalikes"].max()]).tolist()

    def put(k, hx, hz, h, mt, want, clear=0.9, skip=False):
        n = 16
        cx = (0.9 + hx)[:, None] + R(n) * (W0 - 1.8 - 2 * hx).clamp(min=0)[:, None]
        cz = (0.9 + hz)[:, None] + R(n) * (D - 1.8 - 2 * hz).clamp(min=0)[:, None]
        if skip:
            on[:, k] = False
            return cx[:, 0], cz[:, 0]
        e = lambda t: t[:, None, None]
        hit = on[:, None] & (cx[..., None] + e(hx) + clear > lo[:, None, :, 0]) & (cx[..., None] - e(hx) - clear < hi[:, None, :, 0]) \
            & (cz[..., None] + e(hz) + clear > lo[:, None, :, 2]) & (cz[..., None] - e(hz) - clear < hi[:, None, :, 2])
        dx = (cx - st[:, None, 0]).abs() - hx[:, None]
        dz = (cz - st[:, None, 2]).abs() - hz[:, None]
        ok = ~hit.any(-1) & (torch.hypot(dx.clamp(min=0), dz.clamp(min=0)) > 1.3) & (W0 - 1.8 - 2 * hx > 0)[:, None]
        i = ok.int().argmax(1, keepdim=True)
        x, z = cx.gather(1, i)[:, 0], cz.gather(1, i)[:, 0]
        lo[:, k] = torch.stack([x - hx, zero, z - hz], -1)
        hi[:, k] = torch.stack([x + hx, h, z + hz], -1)
        on[:, k], mat[:, k] = want & ok.any(1), mt
        return x, z

    along = R(N_OCC) < 0.5
    occ = []
    for k in range(N_OCC):
        half = U(0.6, 1.0)
        occ.append(put(OCC + k, torch.where(along[:, k], half, 0.08), torch.where(along[:, k], 0.08, half), U(1.0, 1.6), PLATM, q["movers"] > k, skip=not busy[0]))
    ncon = q["containers"]
    for k in range(N_CON):
        hs = U(0.45, 0.6)
        put(CON + k, hs, hs, U(0.7, 1.0), GATEM, ncon > k, skip=not busy[1])
    fl = R(N_FEN) < 0.5
    for k in range(N_FEN):
        half = U(0.6, 1.5)
        put(FEN + k, torch.where(fl[:, k], half, 0.05), torch.where(fl[:, k], 0.05, half), U(1.0, 1.5), FENCE, q["fences"] > k, skip=not busy[2])
    w.update(con_full=hi[:, CON:CON + N_CON, 1].clone(), con_has=on[:, CON:CON + N_CON].clone())

    # movers roll along the far side of their occluder (away from the start), past both of its ends
    mr, mv_ = U(0.2, 0.3, N_MOV), U(0.6, 1.6, N_MOV)
    ma, mb = [], []
    for k in range(N_MOV):
        ox, oz = occ[k]
        al = along[:, k]
        half = torch.where(al, hi[:, OCC + k, 0] - ox, hi[:, OCC + k, 2] - oz) + 1.0
        nx = torch.where(al, 0.0, torch.where(ox > st[:, 0], 1.0, -1.0))
        nz = torch.where(al, torch.where(oz > st[:, 2], 1.0, -1.0), 0.0)
        cx, cz = ox + 0.8 * nx, oz + 0.8 * nz
        tx, tz = al.float(), (~al).float()
        for sg, out in ((-1, ma), (1, mb)):
            out.append(torch.stack([(cx + sg * tx * half).clamp(0.5, None).minimum(W0 - 0.5), mr[:, k], (cz + sg * tz * half).clamp(0.5, None).minimum(D - 0.5)], -1))
    ma, mb = torch.stack(ma, 1), torch.stack(mb, 1)
    w.update(mov_on=(q["movers"][:, None] > torch.arange(N_MOV, device=dev)) & on[:, OCC:OCC + N_OCC], mov_a=ma, mov_b=mb, mov_r=mr,
             mov_T=((mb - ma).norm(dim=-1) / (mv_ * DT)).clamp(min=1), mov_dwell=U(5, 20, N_MOV).round(), mov_loop=torch.ones(m, N_MOV, dtype=torch.bool, device=dev),
             mov_dst=mb[:, None].expand(m, N_TRIAL, N_MOV, 3).clone(), mov_col=hsv(U(0, 1, N_MOV), U(0.6, 0.95, N_MOV), U(0.75, 1.0, N_MOV)))

    # mobiles hang 0.9 m in from room 0's walls; inputs: a secret button (never the pause button) or the stick's x, y or size
    pm = U(0, 1, N_MOB) * per[:, None]
    ax_ = torch.where(pm < a[:, None], pm, torch.where(pm < (a + b)[:, None], a[:, None], torch.where(pm < (2 * a + b)[:, None], (2 * a + b)[:, None] - pm, 0.0))) + 0.65
    az_ = torch.where(pm < a[:, None], 0.0, torch.where(pm < (a + b)[:, None], pm - a[:, None], torch.where(pm < (2 * a + b)[:, None], b[:, None], per[:, None] - pm))) + 0.65
    ax_ = ax_.clamp(min=0.9).minimum(W0[:, None] - 0.9)
    az_ = az_.clamp(min=0.9).minimum(D[:, None] - 0.9)
    ay_ = torch.minimum(U(1.9, 2.3, N_MOB), w["wall_h"][:, None] - 0.5)
    pb = w["btn_fn"][:, 7:8]
    bi = (R(N_MOB) * (nb - 1)).floor().long()
    bi = bi + (bi >= pb).long()
    src = torch.where(R(N_MOB) < 0.6, bi, nb + (R(N_MOB) * 3).floor().long().clamp(max=2))
    kmob = torch.arange(N_MOB, device=dev)
    mon = torch.where(kmob < 2, q["mobiles"][:, None] > kmob, q["decoys"][:, None] > kmob - 2)
    w.update(mob_on=mon, mob_yoked=(kmob >= 2).expand(m, N_MOB), mob_anchor=torch.stack([ax_, ay_, az_], -1), mob_kind=(R(N_MOB) * 3).floor().long().clamp(max=2),
             mob_src=src, mob_col=hsv(U(0, 1, N_MOB), U(0.6, 0.9, N_MOB), U(0.8, 1.0, N_MOB)), mob_lag=U(20, 200, N_MOB).round().long(),
             mob_t0=torch.zeros_like(nsw), mob_t1=torch.full_like(nsw, 10 ** 9))

    # look-alikes: same body and colour within 5%, spawned clear of boxes, of the start and of each other
    nla, las = q["lookalikes"], []
    for k in range(N_LOOK):
        cx = 0.8 + R(16) * (W0 - 1.6)[:, None]
        cz = 0.8 + R(16) * (D - 1.6)[:, None]
        if not busy[3]:
            las.append((cx[:, 0], cz[:, 0]))
            continue
        inb = on[:, None] & (cx[..., None] > lo[:, None, :, 0] - 0.45) & (cx[..., None] < hi[:, None, :, 0] + 0.45) \
            & (cz[..., None] > lo[:, None, :, 2] - 0.45) & (cz[..., None] < hi[:, None, :, 2] + 0.45) & (hi[:, None, :, 1] > w["step_h"][:, None, None])
        ok = ~inb.any(-1) & (torch.hypot(cx - st[:, None, 0], cz - st[:, None, 2]) > 1.2)
        for px_, pz_ in las:
            ok = ok & (torch.hypot(cx - px_[:, None], cz - pz_[:, None]) > 0.8)
        i = ok.int().argmax(1, keepdim=True)
        las.append((cx.gather(1, i)[:, 0], cz.gather(1, i)[:, 0]))
    lx, lz = torch.stack([t[0] for t in las], 1), torch.stack([t[1] for t in las], 1)
    w.update(la_on=nla[:, None] > torch.arange(N_LOOK, device=dev), la_pos0=torch.stack([lx, torch.zeros_like(lx), lz], -1), la_yaw0=U(-math.pi, math.pi, N_LOOK),
             la_tint=U(0.95, 1.05, N_LOOK, 3), la_lag=U(20, 200, N_LOOK).round().long(), la_hold=U(2, 15, N_LOOK).round().long(),
             la_babble=torch.zeros(m, dtype=torch.bool, device=dev))

    # others and causes
    weak = (q["weak"] * 4).floor().clamp(max=3).long()
    w["ent_r"] = torch.where((weak == 2)[:, None], torch.minimum(w["ent_r"], 0.35 * w["jump_h"][:, None]), w["ent_r"])
    w.update(ent_chase=torch.stack([q["chaser"], torch.zeros_like(q["chaser"])], 1) & w["ent_on"], ent_cos=(math.pi - torch.deg2rad(q["blind"])).cos()[:, None].expand(m, N_ENT),
             ent_weak=weak[:, None].expand(m, N_ENT).clone(), ent_cue=(q["cue"] * 4).floor().clamp(max=3).long(),
             ent_post=torch.zeros(m, N_ENT, dtype=torch.bool, device=dev),
             cue_col=hsv(U(0, 0.12), U(0.8, 1.0), U(0.9, 1.0)))

    # game layer
    w.update(title=q["title"], title_btn=(R() * nb).floor().long().clamp(max=nb - 1), dlg_rate=q["dialog"] / 600, dlg_btn=(R() * nb).floor().long().clamp(max=nb - 1),
             dlg_col=hsv(U(0, 1), U(0.0, 0.5), U(0.05, 0.3)), title_col=hsv(U(0, 1), U(0.4, 0.9), U(0.3, 0.8)), glyph_col=hsv(U(0, 1), U(0.0, 0.3), U(0.85, 1.0)),
             shine=~q["cue_lie"])
    zc = [(hi[:, 4 + 3 * j, 2] + lo[:, 5 + 3 * j, 2]) / 2 for j in range(2)]
    rx0, rx1 = w["room_x0"], w["room_x1"]
    true_pts = torch.stack([st[:, ::2], torch.stack([rx1[:, 0] - 0.6, zc[0]], -1), torch.stack([rx0[:, 1] + 0.6, zc[0]], -1),
                            torch.stack([rx1[:, 1] - 0.6, zc[1]], -1), torch.stack([rx0[:, 2] + 0.6, zc[1]], -1), w["col_pos"][:, 5, ::2]], 1)
    cen = torch.stack([W0 / 2, D / 2], -1)[:, None]
    true_pts = torch.where((rooms < 2)[:, None, None] & (torch.arange(6, device=dev) > 0)[:, None], cen, true_pts)
    true_pts = torch.where((rooms == 2)[:, None, None] & (torch.arange(6, device=dev) > 2)[:, None], torch.stack([rx1[:, 1] - 1.5, D / 2], -1)[:, None], true_pts)
    lie = torch.stack([0.8 + R(6) * (W0 - 1.6)[:, None], 0.8 + R(6) * (D - 1.6)[:, None]], -1)
    lie[:, 0] = st[:, ::2]
    w.update(path_on=q["path"], path_pts=torch.where(q["cue_lie"][:, None, None], lie, true_pts), path_w=U(0.35, 0.6))

    # test scenes only (fixtures.py sets these; generate() leaves them inert)
    w.update(trial_len=torch.zeros_like(nsw), trial_pos=st[:, None].expand(m, N_TRIAL, 3).clone(), trial_yaw=w["start_yaw"][:, None].expand(m, N_TRIAL).clone(),
             trial_spin=torch.zeros_like(nsw), trial_end_pickup=torch.zeros(m, dtype=torch.bool, device=dev), trial_next=torch.zeros_like(nsw))
