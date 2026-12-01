import math

import pytest
import torch

from couch.adapter.base import STICK

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Proc3D runs on CUDA")

from couch.sim import proc3d as P  # noqa: E402
from couch.sim import proc3d_world as W  # noqa: E402


def blank(n=2, cam=1, hw=(32, 32), **phys):
    env = P.Proc3DEnv(n_envs=n, hw=hw, device="cuda", seed=0, episode_len=100_000)
    env.reset()
    for t in (env.box_on, env.wed_on, env.pit_on, env.ent_on, env.ball_on, env.col_left):
        t[:] = False
    env.arena[:] = torch.tensor([-50.0, -50.0, 50.0, 50.0], device="cuda")
    ph = dict(grav=20.0, jump_h=1.2, move_v=4.0, turn_slow=0.15, turn_fast=0.3, tau_acc=0.1, tau_stop=0.1, traction=math.radians(35),
              step_h=0.3, dash_mul=1.5, push_k=1.0, pit_dmg=0.3, dmg_ent=0.3, throw_v=7.0, throw_up=3.0, gate_t=1.0, jump_tap=1.0,
              face_v=1e3, turn_tau=0.0, hurt_h=1e3, cam_step=0.0, lives=0, lives_left=0, latency=0, can=True, fn_on=True, pit_haz=True)
    ph.update(phys)
    for k, v in ph.items():
        getattr(env, k)[:] = v
    env.jump_v[:] = (2 * env.grav * env.jump_h).sqrt()
    env.cam_kind[:], env.ctrl_mode[:], env.stick_rot[:], env.mirror[:] = cam, 0, 0.0, 1.0
    env.btn_fn[:] = torch.arange(len(W.FUNCS), device="cuda")
    plain(env)
    place(env, (0.0, 0.0, 0.0))
    return env


def plain(env):
    # no nursery or game-layer content: the foundation's world
    for k in ("la_on", "mob_on", "mov_on", "con_has", "gate_has", "title", "title_on", "dlg_on", "ent_chase", "path_on", "con_open", "plate_lit"):
        getattr(env, k)[:] = False
    env.dlg_rate[:], env.ent_weak[:], env.ent_cos[:], env.ent_cue[:], env.n_sw[:], env.sw_rule[:], env.sw_cause[:] = 0.0, 0, -1.0, 0, 1, 0, 0
    env.shine[:], env.trial_len[:] = True, 0
    env.refresh()


def place(env, xyz, yaw=0.0, i=slice(None)):
    p = torch.tensor(xyz, device="cuda", dtype=torch.float32)
    for t in (env.pos, env.safe_pos, env.start_pos):
        t[i] = p
    env.vel[i], env.yaw[i], env.cam_yaw[i], env.start_yaw[i], env.grounded[i], env.sup[i] = 0.0, yaw, yaw, yaw, True, 0


def box(env, k, lo, hi, i=slice(None), mat=W.WALL):
    env.box_lo[i, k] = torch.tensor(lo, device="cuda", dtype=torch.float32)
    env.box_hi[i, k] = torch.tensor(hi, device="cuda", dtype=torch.float32)
    env.box_on[i, k], env.box_mat[i, k] = True, mat
    if k == W.GATE:
        env.gate_has[i] = True
    env.refresh()


def pad(env, stick="center", fns=()):
    p = torch.zeros(env.n, 1 + env.nb, dtype=torch.long, device="cuda")
    p[:, 0] = STICK[stick]
    for f in fns:
        p[torch.arange(env.n), 1 + env.btn_fn[:, f]] = 1
    return p


def run(env, k, stick="center", fns=()):
    out = []
    for _ in range(k):
        env.step(pad(env, stick, fns))
        out.append(env.telem())
    return out


def test_step_returns_only_pixels_and_first():
    env = P.Proc3DEnv(n_envs=3, hw=(24, 32), device="cuda", seed=3)
    r = env.reset()
    s = env.step(torch.zeros(3, 1 + env.nb, dtype=torch.long))
    for out in (r, s):
        assert isinstance(out, tuple) and len(out) == 2
        assert out[0].dtype == torch.uint8 and out[0].shape == (3, 24, 32, 3) and out[0].is_cuda
        assert out[1].dtype == torch.bool and out[1].shape == (3,)
    assert r[1].all() and not s[1].any()


def test_walking_off_a_ledge_falls():
    env = blank()
    box(env, W.PLAT, (-5, 0, -5), (5, 1.0, 4))
    place(env, (0.0, 1.0, 3.0))
    tr = run(env, 25, "forward")
    ys = torch.stack([t["pos"][:, 1] for t in tr])
    assert (torch.stack([t["vel"][:, 1] for t in tr]) < -1).any(0).all()
    assert (ys[-1].abs() < 1e-3).all() and tr[-1]["grounded"].all() and (tr[-1]["pos"][:, 2] > 4.3).all()


def test_pit_hurts_and_respawns_in_the_same_world():
    env = blank()
    env.pit_on[:, 0] = True
    env.pit_lo[:, 0] = torch.tensor([-10.0, 2.0], device="cuda")
    env.pit_hi[:, 0] = torch.tensor([10.0, 4.0], device="cuda")
    env.pit_d[:, 0] = 3.0
    world0 = env.telem()["world"]
    firsts, tr = [], []
    for _ in range(40):
        firsts.append(env.step(pad(env, "forward" if len(tr) < 6 else "center"))[1])
        tr.append(env.telem())
    ev = {k: torch.stack([t["events"][k] for t in tr]).any(0) for k in ("fall", "respawn", "hurt")}
    assert ev["fall"].all() and ev["respawn"].all() and ev["hurt"].all()
    assert (tr[-1]["health"] < 0.75).all() and (tr[-1]["pos"][:, 2] < 2.0 - 0.8).all() and (tr[-1]["pos"][:, 1] == 0).all()
    assert (torch.stack([t["pos"][:, 1] for t in tr]) < -2.5).any(0).all()
    assert not torch.stack(firsts).any()
    for k, v in tr[-1]["world"].items():
        assert torch.equal(v, world0[k]), k


def test_walking_into_a_gap_falls_but_a_jump_crosses_it_and_the_apex_is_jump_height():
    env = blank()
    env.pit_on[:, 0] = True
    env.pit_lo[:, 0] = torch.tensor([-10.0, 2.0], device="cuda")
    env.pit_hi[:, 0] = torch.tensor([10.0, 3.5], device="cuda")
    env.pit_d[:, 0] = 3.0
    tr = []
    for _ in range(15):
        p = pad(env, "forward")
        t = env.telem() if not tr else tr[-1]
        go = (t["pos"][1, 2] > 1.5) & t["grounded"][1] & (t["pos"][1, 2] < 2.0)
        p[1, 1 + env.btn_fn[1, P.JUMP]] = int(go)
        env.step(p)
        tr.append(env.telem())
    fell = torch.stack([t["events"]["fall"] for t in tr]).any(0)
    assert fell[0] and not fell[1] and tr[-1]["pos"][1, 2] > 3.5 and tr[-1]["pos"][1, 1] == 0
    env = blank()
    tr = run(env, 1, "center", [P.JUMP]) + run(env, 12)
    apex = torch.stack([t["pos"][:, 1] for t in tr]).amax(0)
    assert ((apex - env.jump_h).abs() < 0.05).all(), apex


def test_ramp_under_traction_is_climbed_and_steep_slope_slides_back():
    env = blank()
    for i, deg in enumerate((20.0, 55.0)):
        h = 1.5
        env.wed_lo[i, 0] = torch.tensor([0.0, 0.0, -1.0], device="cuda")
        env.wed_hi[i, 0] = torch.tensor([h / math.tan(math.radians(deg)), h, 1.0], device="cuda")
        env.wed_on[i, 0] = True
    place(env, (-1.0, 0.0, 0.0), yaw=math.pi / 2)
    tr = run(env, 30, "forward")
    ymax = torch.stack([t["pos"][:, 1] for t in tr]).amax(0)
    assert ymax[0] > 1.3 and ymax[1] < 0.6, ymax
    assert tr[-1]["pos"][1, 0] < 0.4


def test_low_step_is_walked_up_and_higher_one_needs_a_jump():
    env = blank()
    box(env, W.PLAT, (-2, 0, 1.5), (2, 0.2, 12), i=0)
    box(env, W.PLAT, (-2, 0, 1.5), (2, 0.8, 12), i=1)
    tr = run(env, 15, "forward")
    assert abs(tr[-1]["pos"][0, 1].item() - 0.2) < 1e-4 and tr[-1]["pos"][0, 2] > 2.5
    assert tr[-1]["pos"][1, 1] == 0 and tr[-1]["pos"][1, 2] < 1.5 - 0.25
    tr = run(env, 1, "forward", [P.JUMP]) + run(env, 15, "forward")
    assert abs(tr[-1]["pos"][1, 1].item() - 0.8) < 1e-4 and tr[-1]["pos"][1, 2] > 2.0


def test_pushing_moves_the_crate_and_a_crate_lost_in_a_pit_returns():
    env = blank()
    box(env, W.CRATE, (-0.5, 0, 1.0), (0.5, 0.6, 2.0), mat=W.CRATEM)
    env.pit_on[1, 0] = True
    env.pit_lo[1, 0] = torch.tensor([-10.0, 2.6], device="cuda")
    env.pit_hi[1, 0] = torch.tensor([10.0, 5.0], device="cuda")
    env.pit_d[1, 0] = 3.0
    env.crate_spawn[1] = torch.tensor([3.0, 0.0, -3.0], device="cuda")
    tr = run(env, 12, "forward")
    assert torch.stack([t["events"]["push"] for t in tr]).any(0).all()
    assert tr[-1]["crate_lo"][0, 2] > 2.0 and tr[-1]["pos"][0, 2] < tr[-1]["crate_lo"][0, 2]
    assert (torch.stack([t["crate_lo"][1, 1] for t in tr]) < -1).any()
    assert torch.allclose(tr[-1]["crate_lo"][1], env.crate_spawn[1])


def test_grab_then_throw_on_an_arc_and_a_hit_disables_an_entity():
    env = blank(throw_up=5.0)
    env.ball_on[:, 0] = True
    env.ball_pos[:, 0] = torch.tensor([0.0, 0.25, 0.8], device="cuda")
    env.ent_on[1, 0], env.ent_state[1, 0], env.ent_yaw[1, 0] = True, P.PATROL, math.pi / 2
    env.ent_pos[1, 0] = torch.tensor([0.0, 0.0, 3.5], device="cuda")
    env.ent_home_lo[1, 0] = torch.tensor([-0.1, 3.4], device="cuda")
    env.ent_home_hi[1, 0] = torch.tensor([0.1, 3.6], device="cuda")
    env.ent_sight[1, 0], env.ent_r[1, 0] = 0.0, 0.5
    tr = run(env, 1, "center", [P.INTERACT]) + run(env, 2)
    assert (tr[-1]["held"] == 0).all() and tr[0]["events"]["grab"].all()
    tr = run(env, 1, "center", [P.INTERACT]) + run(env, 14)
    assert tr[0]["events"]["throw"].all() and (tr[-1]["held"] == -1).all()
    z = torch.stack([t["ball_pos"][0, 0, 2] for t in tr])
    y = torch.stack([t["ball_pos"][0, 0, 1] for t in tr])
    assert z[-1] > 3.0 and y.max() > 1.3 and abs(y[-1].item() - 0.25) < 0.05
    assert tr[-1]["ent_state"][1, 0] == P.DISABLED and torch.stack([t["events"]["disable"] for t in tr])[:, 1].any()


def test_switch_opens_its_gate():
    env = blank()
    box(env, W.SWITCH, (-0.5, 0, 1.5), (0.5, 0.12, 2.5), mat=W.SWITCHM)
    box(env, W.GATE, (-1, 0, 6), (1, 2.5, 6.25), mat=W.GATEM)
    env.gate_full[:] = 2.5
    tr = run(env, 8, "forward") + run(env, 15)
    assert tr[-1]["sw_on"].all() and torch.stack([t["events"]["switch"] for t in tr]).sum(0).eq(1).all()
    tops = torch.stack([t["gate_top"] for t in tr])
    assert (tops[-1] == 0).all() and not tr[-1]["gate_on"].any() and (tops.diff(dim=0) <= 0).all()


def test_collectible_vanishes_and_ticks_the_hud():
    env = blank(hw=(96, 96))
    env.col_left[:, 0] = True
    env.col_pos[:, 0] = torch.tensor([0.0, 0.7, 1.5], device="cuda")
    env.hud_corner[:] = 0
    tr = run(env, 8, "forward")
    fr = env.step(pad(env))[0]
    t = env.telem()
    assert torch.stack([x["events"]["pickup"] for x in tr]).sum(0).eq(1).all() and (t["collected"] == 1).all() and not t["col_left"][:, 0].any()
    for i in range(env.n):
        sc = env.hud_sc[i].item()
        ps = 0.045 * sc
        r, c = int((0.04 + 0.05 * sc + 0.4 * ps + ps / 2) * env.H), int((0.04 + ps / 2) * env.W)
        assert (fr[i, r, c].float() - env.col_col[i] * 255).abs().max() <= 1.5


def entity(env, i, z, yaw):
    env.ent_on[i, 0], env.ent_state[i, 0], env.ent_t[i, 0], env.ent_yaw[i, 0] = True, P.PATROL, 0, yaw
    env.ent_pos[i, 0] = torch.tensor([0.0, 0.0, z], device="cuda")
    env.ent_home_lo[i, 0] = torch.tensor([-5.0, -5.0], device="cuda")
    env.ent_home_hi[i, 0] = torch.tensor([5.0, 5.0], device="cuda")
    env.ent_r[i, 0], env.ent_range[i, 0], env.ent_sight[i, 0] = 0.6, 4.0, 8.0
    env.ent_tw[i, 0], env.ent_tl[i, 0], env.ent_tr[i, 0], env.ent_lv[i, 0] = 6, 4, 10, 8.0


def test_lunge_from_the_front_is_telegraphed_hurts_and_knocks_back():
    env = blank()
    entity(env, slice(None), 3.0, math.pi)
    tr = run(env, 15)
    states = torch.stack([t["ent_state"][:, 0] for t in tr])
    first_lunge = (states == P.LUNGE).int().argmax(0)
    assert ((states == P.WIND).sum(0) >= 5).all() and (first_lunge > 5).all()
    hurt = torch.stack([t["events"]["hurt"] for t in tr])
    k = hurt.int().argmax(0)
    assert hurt.any(0).all() and (k >= first_lunge).all()
    after = tr[k[0]]
    assert (after["health"] < 0.75).all() and (after["vel"][:, 2] < -3).all() and (after["vel"][:, 1] > 0).all()


def test_interaction_from_behind_disables_but_not_from_the_front():
    env = blank()
    entity(env, 0, 1.2, 0.0)
    entity(env, 1, 1.2, math.pi)
    env.ent_range[:, 0] = 0.0
    tr = run(env, 1, "center", [P.INTERACT]) + run(env, 3)
    assert tr[-1]["ent_state"][0, 0] == P.DISABLED and tr[0]["events"]["disable"][0]
    assert tr[-1]["ent_state"][1, 0] != P.DISABLED and not torch.stack([t["events"]["disable"] for t in tr])[:, 1].any()


def test_pause_freezes_and_unfreezes():
    env = blank()
    entity(env, slice(None), 4.0, 0.0)
    env.ent_sight[1, 0] = 0.0
    f0 = env.step(pad(env))[0].float().mean()
    run(env, 1, "center", [P.PAUSE])
    t0, et0 = env.telem(), env.ent_t.clone()
    assert t0["paused"].all() and t0["events"]["pause"].all()
    fr, _ = env.step(pad(env, "forward"))
    tr = run(env, 5, "forward")
    for k in ("pos", "ent_pos", "ent_yaw", "ent_state", "ball_pos"):
        assert torch.equal(tr[-1][k], t0[k]), k
    assert torch.equal(env.ent_t, et0) and fr.float().mean() < 0.7 * f0
    run(env, 1, "forward", [P.PAUSE])
    tr = run(env, 5, "forward")
    assert not tr[-1]["paused"].any() and (tr[-1]["pos"][:, 2] > t0["pos"][:, 2] + 0.5).all()
    assert (tr[-1]["ent_yaw"][0, 0] - t0["ent_yaw"][0, 0]).abs() > 0.1


def test_bindings_differ_by_seed_and_a_seed_repeats_exactly():
    def roll(seed):
        env = P.Proc3DEnv(n_envs=4, hw=(32, 32), device="cuda", seed=seed, episode_len=12)
        g = torch.Generator(device="cuda").manual_seed(7)
        frames = [env.reset()[0]]
        for _ in range(20):
            p = torch.cat([torch.randint(0, 41, (4, 1), generator=g, device="cuda"),
                           (torch.rand(4, env.nb, generator=g, device="cuda") < 0.3).long()], 1)
            frames.append(env.step(p)[0])
        return torch.stack(frames), env.telem()

    a, ta = roll(1)
    b, tb = roll(1)
    c, tc = roll(2)
    assert torch.equal(a, b) and torch.equal(ta["pos"], tb["pos"]) and torch.equal(ta["world"]["btn_fn"], tb["world"]["btn_fn"])
    assert not torch.equal(ta["world"]["btn_fn"], tc["world"]["btn_fn"])
    assert not torch.equal(ta["world"]["stick_rot"], tc["world"]["stick_rot"]) and not torch.equal(a, c)


def test_death_respawns_at_start_world_persists_and_only_episode_end_sets_first():
    env = blank()
    env.pit_on[:, 0] = True
    env.pit_lo[:, 0] = torch.tensor([-10.0, 2.0], device="cuda")
    env.pit_hi[:, 0] = torch.tensor([10.0, 4.0], device="cuda")
    env.pit_d[:, 0] = 3.0
    env.health[:] = 0.2
    env.col_left[:, 0] = True
    env.col_pos[:, 0] = torch.tensor([5.0, 0.7, 0.0], device="cuda")
    place(env, (0.0, 0.0, 1.0))
    env.start_pos[:] = torch.tensor([0.0, 0.0, -3.0], device="cuda")
    world0, firsts, tr = env.telem()["world"], [], []
    for k in range(30):
        firsts.append(env.step(pad(env, "forward" if k < 4 else "center", [P.PAUSE] if k == 20 else ()))[1])
        tr.append(env.telem())
    assert torch.stack([t["events"]["death"] for t in tr]).any(0).all() and not torch.stack(firsts).any()
    assert torch.allclose(tr[-1]["pos"], env.start_pos) and (tr[-1]["health"] == 1).all() and tr[-1]["paused"].all()
    assert all(torch.equal(v, world0[k]) for k, v in tr[-1]["world"].items()) and tr[-1]["col_left"][:, 0].all()
    env.ep_len[:] = env.ep_t + 1
    fr, first = env.step(pad(env))
    t = env.telem()
    assert first.all() and not t["paused"].any() and (t["fade"] == 0).all() and not torch.equal(t["world"]["box_lo"], world0["box_lo"])


def test_generated_worlds_are_solvable_by_construction_and_varied():
    env = P.Proc3DEnv(n_envs=1024, hw=(16, 16), device="cuda", seed=11)
    env.reset()
    t = env.telem()
    w = t["world"]
    x, z = t["pos"][:, 0], t["pos"][:, 2]
    assert ((x > 0.3) & (x < w["room_x1"][:, 0] - 0.3) & (z > 0.3) & (z < w["depth"] - 0.3)).all()
    lo, hi = w["box_lo"], w["box_hi"]
    inside = w["box_on"] & (x[:, None] > lo[..., 0] - 0.3) & (x[:, None] < hi[..., 0] + 0.3) & (z[:, None] > lo[..., 2] - 0.3) \
        & (z[:, None] < hi[..., 2] + 0.3) & (hi[..., 1] > w["step_h"][:, None])
    assert not inside.any()
    band, can = w["band"], w["can"]
    jh, step, trac = w["jump_h"][:, None], w["step_h"][:, None], w["traction"][:, None]
    t_up = w["jump_v"] / w["grav"]
    tk = torch.arange(1, 32, device="cuda") * 0.1
    h2 = (w["jump_v"][:, None] * tk - 0.5 * w["grav"][:, None] * tk ** 2).topk(2, dim=1).values[:, 1]
    reach_eff = torch.where(can[:, 2], 0.85 * w["move_v"] * torch.where(can[:, 4], w["dash_mul"], 1.0) * 0.1 * ((2 * t_up / 0.1 + 1e-4).floor() - 1), 0.0)[:, None]
    climb = torch.where(can[:, 2:3], 0.9 * (h2[:, None] - 0.02), step)
    assert (climb[can[:, 2]] < jh[can[:, 2]] - 0.05).all() and (reach_eff[:, 0] < 0.8 * w["move_v"] * w["dash_mul"] * 2 * t_up).all()
    pw = w["pit_hi"][..., 0] - w["pit_lo"][..., 0]
    h = hi[:, W.PLAT:W.PLAT + 2, 1]
    wt = (w["wed_hi"][:, 0::2, 1] - w["wed_lo"][:, 0::2, 1]) / (w["wed_hi"][:, 0::2, 0] - w["wed_lo"][:, 0::2, 0]).clamp(min=1e-6)
    # an obstacle past this body's effective limits (abilities included) always leaves a lane of at least 2.5 body widths
    over = ((band == W.GAP) & (pw > reach_eff)) | ((band == W.LEDGE) & (h > climb)) \
        | ((band == W.SLOPE) & ((wt.atan() > trac - 0.02) | (wt * P.BODY_R > step - 0.01))) \
        | ((band == W.DROP) & (w["pit_d"] > torch.where(can[:, 2:3], 0.8 * (h2[:, None] - 0.02), step)))
    assert torch.equal(over, w["beyond"]) and w["lane"][over].all()
    span = torch.where(w["pit_on"], w["pit_hi"][..., 1] - w["pit_lo"][..., 1], hi[:, W.PLAT:W.PLAT + 2, 2] - lo[:, W.PLAT:W.PLAT + 2, 2])
    assert (w["depth"][:, None] - span >= 1.6 - 1e-4)[w["lane"]].all() and (w["depth"][:, None] - span < 1e-4)[~w["lane"] & (band != W.FLAT)].all()
    assert (w["pit_haz"] == (w["pit_on"] & ((band != W.DROP) | over))).all()
    assert (w["box_on"][:, W.BRIDGE:W.BRIDGE + 2][band == W.CHASM]).all()
    chasm_w = pw[band == W.CHASM]
    assert (chasm_w > (w["move_v"] * w["dash_mul"] * 2 * t_up)[:, None].expand_as(pw)[band == W.CHASM]).all() and chasm_w.numel() > 0
    # both sides of every limit occur
    for k in (W.GAP, W.LEDGE, W.SLOPE, W.DROP):
        assert (over & (band == k)).any() and (~over & (band == k)).any(), W.BANDS[k]
    assert (w["box_hi"][:, W.SWITCH, 0] < w["box_lo"][:, W.GATE, 0]).all()
    d1 = w["gate_door"] == 1
    bend = torch.where(band[:, 0] == W.FLAT, w["room_x0"][:, 1], torch.where(w["pit_on"][:, 0], w["pit_hi"][:, 0, 0], hi[:, W.PLAT, 0]))
    assert (lo[:, W.SWITCH, 0] > bend)[d1].all()
    sw = (lo[:, W.SWITCH] + hi[:, W.SWITCH]) / 2
    other = w["box_on"] & (torch.arange(W.N_BOX, device="cuda") != W.SWITCH)
    assert not (other & (sw[:, None, 0] + 0.5 > lo[..., 0]) & (sw[:, None, 0] - 0.5 < hi[..., 0]) & (sw[:, None, 2] + 0.5 > lo[..., 2])
                & (sw[:, None, 2] - 0.5 < hi[..., 2]) & (hi[..., 1] > 0.0)).any()
    el, eh, er = w["ent_home_lo"], w["ent_home_hi"], w["ent_r"]
    assert ((el[..., 1] >= er + 2 * P.BODY_R - 1e-4) & (eh[..., 1] <= w["depth"][:, None] - er - 2 * P.BODY_R + 1e-4)
            & (eh[..., 0] <= w["room_x1"][:, 1:] - er - 2 * P.BODY_R + 1e-4))[w["ent_on"]].all()
    for k in range(6):
        assert (band == k).any()
    for k in range(3):
        assert (w["cam_kind"] == k).any()
    assert (w["ctrl_mode"] == 0).any() and (w["ctrl_mode"] == 1).any() and (w["mirror"] < 0).any() and (w["mirror"] > 0).any()


def test_random_play_keeps_bodies_out_of_walls_and_above_the_void():
    env = P.Proc3DEnv(n_envs=64, hw=(16, 16), device="cuda", seed=5, episode_len=150)
    env.reset()
    g = torch.Generator(device="cuda").manual_seed(1)
    for k in range(300):
        if k % 4 == 0:
            p = torch.cat([torch.randint(0, 41, (64, 1), generator=g, device="cuda"), (torch.rand(64, env.nb, generator=g, device="cuda") < 0.25).long()], 1)
            p[torch.arange(64), 1 + env.btn_fn[:, P.PAUSE]] = 0
        env.step(p)
        t = env.telem()
        x, y, z = t["pos"].unbind(-1)
        lo, hi = env.box_lo, env.box_hi
        deep = env.box_on & (x[:, None] > lo[..., 0] + 0.1) & (x[:, None] < hi[..., 0] - 0.1) & (z[:, None] > lo[..., 2] + 0.1) \
            & (z[:, None] < hi[..., 2] - 0.1) & (y[:, None] + 0.1 < hi[..., 1]) & (y[:, None] + P.BODY_H > lo[..., 1] + 0.1)
        a = t["world"]["arena"]
        assert not deep.any() and torch.isfinite(t["pos"]).all() and (y > -5).all()
        assert ((x >= a[:, 0]) & (x <= a[:, 2]) & (z >= a[:, 1]) & (z <= a[:, 3])).all()
        ro = env._camera()[0]
        cam_in = env.box_on & (env.cam_kind > 0)[:, None] & ((ro[:, None] > lo + 0.01) & (ro[:, None] < hi - 0.01)).all(-1)
        assert not cam_in.any()


def gate(env, z0=2.0, th=0.24, h=2.5):
    box(env, W.GATE, (-60, 0, z0), (60, h, z0 + th), mat=W.GATEM)
    env.gate_full[:] = h


def test_entity_cannot_shove_the_body_through_a_closed_gate():
    env = blank(n=4)
    gate(env)
    place(env, (0.0, 0.0, 1.65))
    entity(env, slice(None), 0.5, 0.0)
    env.ent_home_lo[:, 0] = torch.tensor([-5.0, -5.0], device="cuda")
    env.ent_home_hi[:, 0] = torch.tensor([5.0, 1.99], device="cuda")
    env.ent_range[2:, 0], env.ent_v[2:, 0] = 0.0, 2.5
    zs = []
    for _ in range(60):
        env.health[:] = 1.0
        env.step(pad(env, "forward"))
        zs.append(env.pos[:, 2].clone())
    assert (torch.stack(zs) < 2.0 - P.BODY_R + 0.01).all(), torch.stack(zs).amax(0)


def test_thrown_and_carried_balls_stay_behind_a_closed_gate():
    env = blank(n=4, move_v=6.0, dash_mul=1.8, throw_v=9.0, throw_up=2.0)
    gate(env)
    env.ball_on[:, 0], env.ball_r[:, 0] = True, 0.22
    env.ball_pos[:, 0] = torch.tensor([0.0, 0.22, -2.3], device="cuda")
    place(env, (0.0, 0.0, -3.0))
    run(env, 1, "center", [P.INTERACT])
    assert (env.held == 0).all()
    at = torch.tensor([0.5, 0.9, 1.3, 9.0], device="cuda")
    zs = []
    for _ in range(30):
        throw = (env.pos[:, 2] > at) & (env.held == 0)
        p = pad(env, "forward", [P.DASH])
        p[throw, 1 + env.btn_fn[throw, P.INTERACT]] = 1
        env.step(p)
        zs.append(env.ball_pos[:, 0, 2].clone())
    assert (torch.stack(zs) < 2.0).all(), torch.stack(zs).amax(0)


def test_hopping_does_not_climb_a_slope_steeper_than_traction():
    env = blank(traction=math.radians(26), jump_h=1.2, step_h=0.3)
    h = 1.9
    x1 = h / math.tan(math.radians(49))
    env.wed_lo[:, 0] = torch.tensor([0.0, 0.0, -2.0], device="cuda")
    env.wed_hi[:, 0] = torch.tensor([x1, h, 2.0], device="cuda")
    env.wed_on[:, 0] = True
    box(env, W.PLAT, (x1, 0, -2), (8, h, 2))
    place(env, (-1.0, 0.0, 0.0), yaw=math.pi / 2)
    ys = []
    for k in range(60):
        env.step(pad(env, "forward", [P.JUMP] if k % 2 == 0 else []))
        ys.append(env.pos[:, 1].clone())
    assert (torch.stack(ys) < h - 0.05).all(), torch.stack(ys).amax(0)


def test_walking_into_a_gap_always_falls_even_at_dash_speed():
    w = torch.tensor([0.6, 0.9, 1.3, 1.8, 2.1, 2.9], device="cuda").repeat(2)
    env = blank(n=12, move_v=6.0, dash_mul=1.8)
    env.pit_on[:, 0], env.pit_d[:, 0] = True, 3.0
    env.pit_lo[:, 0] = torch.stack([torch.full_like(w, -10.0), torch.full_like(w, 2.0)], -1)
    env.pit_hi[:, 0] = torch.stack([torch.full_like(w, 10.0), 2.0 + w], -1)
    dash = torch.arange(12, device="cuda") >= 6
    fell = torch.zeros(12, dtype=torch.bool, device="cuda")
    for _ in range(20):
        p = pad(env, "forward")
        p[dash, 1 + env.btn_fn[dash, P.DASH]] = 1
        env.step(p)
        fell |= env.telem()["events"]["fall"]
    assert fell.all(), fell


def test_a_ledge_above_jump_height_is_not_reached_by_a_running_jump():
    env = blank(jump_h=1.2, step_h=0.4)
    box(env, W.PLAT, (-5, 0, 2.0), (5, 1.35, 30), i=0)
    box(env, W.PLAT, (-5, 0, 2.0), (5, 1.05, 30), i=1)
    ys = []
    for _ in range(25):
        go = env.pos[:, 2] > 0.9
        p = pad(env, "forward")
        p[go, 1 + env.btn_fn[go, P.JUMP]] = 1
        env.step(p)
        ys.append(env.pos[:, 1].clone())
    ys = torch.stack(ys)
    assert ys[:, 0].max() < 1.34 and (ys[-5:, 1] - 1.05).abs().max() < 1e-3, ys.amax(0)


def test_third_person_avatar_stays_in_view_when_the_boom_is_blocked():
    env = blank(cam=1, hw=(64, 64))
    box(env, 0, (-5, 0, -1.0), (5, 3.0, -0.6))
    env.cam_dist[:], env.cam_h[:] = 4.0, 1.0
    a = env.step(pad(env))[0]
    env.av_col[:] = 1 - env.av_col
    b = env.step(pad(env))[0]
    changed = ((a.int() - b.int()).abs().amax(-1) > 30).sum((1, 2))
    assert (changed > 15).all(), changed
    assert ((env._camera()[0] - env.pos - torch.tensor([0, 1.2, 0], device="cuda")).norm(dim=-1) > 0.5).all()


def test_a_pressed_switch_plate_lights_up():
    env = blank(n=1, cam=0, hw=(64, 64))
    box(env, W.SWITCH, (-0.5, 0, 0.9), (0.5, 0.12, 1.9), mat=W.SWITCHM)
    env.cam_pitch[:] = -0.6
    off = env._frames()
    env.box_on[:, W.SWITCH] = False
    plate = (off.int() - env._frames().int()).abs().amax(-1) > 8
    env.box_on[:, W.SWITCH], env.plate_lit[:, 0] = True, True
    on = env._frames()
    d = (on.int() - off.int()).abs().float().mean(-1)[plate].mean()
    assert plate.sum() > 30 and d > 40, (plate.sum(), d)


def test_point_blank_walls_carry_fine_texture():
    env = P.Proc3DEnv(n_envs=24, hw=(112, 112), device="cuda", seed=21)
    env.reset()
    env.cam_kind[:], env.cam_pitch[:], env.amb[:], env.fog_k[:] = 0, 0.0, 0.55, 0.01
    env.ent_on[:], env.ball_on[:], env.col_left[:] = False, False, False
    env.pos[:, 0], env.pos[:, 1], env.pos[:, 2] = 0.31, 0.0, env.depth / 2
    env.box_on[:, 4:] = False
    env.yaw[:], env.cam_yaw[:] = -math.pi / 2, -math.pi / 2
    lum = env._frames().float().mean(-1)[:, 24:88, 24:88] / 255
    g = ((lum[:, 1:] - lum[:, :-1]).abs().mean((1, 2)) + (lum[:, :, 1:] - lum[:, :, :-1]).abs().mean((1, 2))) / 2
    rel = g / lum.mean((1, 2))
    assert (rel > 0.012).all() and rel.mean() > 0.04, rel


def test_paused_frames_do_not_animate():
    env = P.Proc3DEnv(n_envs=16, hw=(48, 48), device="cuda", seed=4, episode_len=10_000)
    env.reset()
    plain(env)
    env.latency[:] = 0
    env.step(pad(env, fns=[P.PAUSE]))
    a = env.step(pad(env))[0]
    b = env.step(pad(env, "forward"))[0]
    assert env.paused.all() and torch.equal(a, b)


def test_events_clear_on_reset_and_episode_counts_accumulate():
    env = blank()
    for k in range(18):
        env.step(pad(env, fns=[P.JUMP] if k in (0, 9) else []))
    t = env.telem()
    assert (t["counts"]["jump"] == 2).all()
    env.ep_len[:] = env.ep_t + 1
    env.step(pad(env, fns=[P.JUMP]))
    t = env.telem()
    assert not any(v.any() for v in t["events"].values()) and all((v == 0).all() for v in t["counts"].values())
    assert (t["prev_counts"]["jump"] == 3).all()


def test_dropped_ball_keeps_no_velocity_and_a_disabled_ball_does_not_press_the_switch():
    env = blank()
    env.pit_on[:, 0], env.pit_d[:, 0] = True, 3.0
    env.pit_lo[:, 0] = torch.tensor([-10.0, 2.0], device="cuda")
    env.pit_hi[:, 0] = torch.tensor([10.0, 4.0], device="cuda")
    env.ball_on[:, 0], env.ball_pos[:, 0] = True, torch.tensor([0.0, 0.25, 0.8], device="cuda")
    run(env, 1, "center", [P.INTERACT])
    assert (env.held == 0).all()
    for _ in range(12):
        env.step(pad(env, "forward"))
        if (env.held < 0).all():
            break
    assert (env.ball_vel[:, 0, [0, 2]].norm(dim=-1) < 1e-6).all()
    env = blank(n=1)
    box(env, W.SWITCH, (2.5, 0, 2.5), (3.5, 0.12, 3.5), mat=W.SWITCHM)
    env.ball_on[:, 0], env.ball_pos[:, 0] = False, torch.tensor([3.0, 0.3, 3.0], device="cuda")
    run(env, 3)
    assert not env.sw_on.any()


def test_a_ball_carried_by_a_jumping_body_against_a_wall_stays_out_of_it():
    env = blank(n=2)
    box(env, 4, (0.6, 0, -5), (1.3, 4.0, 5))
    env.ball_on[:, 0], env.ball_r[:, 0] = True, 0.32
    env.ball_pos[:, 0] = torch.tensor([0.0, 0.32, 0.8], device="cuda")
    run(env, 1, "center", [P.INTERACT])
    assert (env.held == 0).all()
    env.yaw[:] = 1.0
    xs = []
    for k in range(12):
        env.step(pad(env, "right", [P.JUMP] if k == 4 else []))
        xs.append(env.ball_pos[:, 0, 0].clone())
    assert (torch.stack(xs) < 0.6).all(), torch.stack(xs).amax(0)


FOUNDATION = dict(rooms=1.0, **{k: 0.0 for k in W.NAMES[W.NAMES.index("fixed_cam"):]})


def mid(n, **kv):
    p = torch.full((n, len(W.NAMES)), 0.5, device="cuda")
    for k, v in {**FOUNDATION, **kv}.items():
        p[:, W.IDX[k]] = torch.as_tensor(v, device="cuda", dtype=torch.float32)
    return p


def test_same_params_and_seed_rebuild_the_same_world_in_any_batch_and_slot():
    a = P.Proc3DEnv(n_envs=6, hw=(40, 40), device="cuda", seed=5)
    fa, _ = a.reset()
    t = a.telem()
    b = P.Proc3DEnv(n_envs=3, hw=(40, 40), device="cuda", seed=99)
    fb, _ = b.reset(params=t["params"][[4, 3, 1]], seeds=t["seed"][[4, 3, 1]])
    wb = b.telem()["world"]
    for k, v in t["world"].items():
        assert torch.equal(v[[4, 3, 1]], wb[k]), k
    assert torch.equal(fa[[4, 3, 1]], fb)
    c = P.Proc3DEnv(n_envs=3, hw=(40, 40), device="cuda", seed=99)
    c.reset(params=t["params"][[4, 3, 1]], seeds=t["seed"][[4, 3, 1]] + 1)
    assert not torch.equal(c.box_lo, b.box_lo)


def test_each_parameter_at_0_and_1_gives_what_its_name_says():
    deg, BH, BW = math.degrees, P.BODY_H, 2 * P.BODY_R

    def band_w(w, k):
        return w["band"][:, 0] == k

    t_up = lambda w: w["jump_v"] / w["grav"]
    reach = lambda w: w["move_v"] * 2 * t_up(w)
    get = dict(
        jump_h=lambda w: w["jump_h"] / BH, jump_t=t_up, jump_hold=lambda w: 1 - w["jump_tap"], walk_v=lambda w: w["move_v"] / BH,
        dash=lambda w: w["dash_mul"], accel=lambda w: w["tau_acc"], ice=lambda w: w["tau_stop"], traction=lambda w: deg(1) * w["traction"],
        step=lambda w: w["step_h"] / BH, turn_slow=lambda w: deg(1) * w["turn_slow"], turn_fast=lambda w: deg(1) * w["turn_fast"],
        turn_lag=lambda w: w["turn_tau"], face_v=lambda w: deg(1) * w["face_v"], fall_hurt=lambda w: w["hurt_h"] / w["jump_h"],
        latency=lambda w: w["latency"].float(), tank=lambda w: w["ctrl_mode"].float(), stick_rot=lambda w: deg(1) * w["stick_rot"],
        mirror=lambda w: (w["mirror"] < 0).float(), cam=lambda w: w["cam_kind"].float(), fov=lambda w: deg(1) * 2 * torch.atan(1 / w["focal"]),
        cam_dist=lambda w: w["cam_dist"] / BH, cam_height=lambda w: w["cam_h"] / BH, fp_pitch=lambda w: deg(1) * w["cam_pitch"],
        eye=lambda w: w["eye_h"] / BH, follow_rate=lambda w: w["follow"], cam_step=lambda w: deg(1) * w["cam_step"],
        lives=lambda w: w["lives"].float(), band1=lambda w: w["band"][:, 0].float(), band2=lambda w: w["band"][:, 1].float(),
        gap=lambda w: torch.where(band_w(w, W.GAP), (w["pit_hi"][:, 0, 0] - w["pit_lo"][:, 0, 0]) / reach(w), 0.0),
        ledge=lambda w: torch.where(band_w(w, W.LEDGE), w["box_hi"][:, W.PLAT, 1] / w["jump_h"], 0.0),
        slope=lambda w: ((w["wed_hi"][:, 0, 1] - w["wed_lo"][:, 0, 1]) / (w["wed_hi"][:, 0, 0] - w["wed_lo"][:, 0, 0])).atan() / w["traction"],
        bridge=lambda w: (w["box_hi"][:, W.BRIDGE, 2] - w["box_lo"][:, W.BRIDGE, 2]) / BW,
        drop=lambda w: w["pit_d"][:, 0] / BH, detour=lambda w: w["lane"][:, 0].float(),
        switch_far=lambda w: ((w["box_lo"][:, W.SWITCH] + w["box_hi"][:, W.SWITCH]) / 2 - w["start_pos"])[:, ::2].norm(dim=-1),
        entities=lambda w: w["ent_on"].sum(1).float(), ent_speed=lambda w: w["ent_v"][:, 0] / w["move_v"], windup=lambda w: w["ent_tw"][:, 0] * 0.1,
        lunge=lambda w: w["ent_lv"][:, 0] / w["move_v"], balls=lambda w: w["ball_on"].sum(1).float(), indoor=lambda w: w["indoor"].float(),
        bright=lambda w: w["amb"], fog=lambda w: w["fog_k"], tex_scale=lambda w: w["mat_sc"][:, :11].mean(1),
        rooms=lambda w: 1.0 + (w["box_lo"][:, 6, 1] > 0).float() + (w["box_lo"][:, 9, 1] > 0).float(), fixed_cam=lambda w: (w["cam_kind"] == 3).float(),
        lookalikes=lambda w: w["la_on"].sum(1).float(), mobiles=lambda w: w["mob_on"][:, :2].sum(1).float(), decoys=lambda w: w["mob_on"][:, 2:].sum(1).float(),
        movers=lambda w: w["mov_on"].sum(1).float(), containers=lambda w: w["con_has"].sum(1).float(), fences=lambda w: w["box_on"][:, W.FEN:W.FEN + 3].sum(1).float(),
        chaser=lambda w: w["ent_chase"].any(1).float(), blind=lambda w: deg(1) * (math.pi - w["ent_cos"][:, 0].clamp(-1, 1).acos()),
        weak=lambda w: w["ent_weak"][:, 0].float(), cue=lambda w: w["ent_cue"].float(), switches=lambda w: w["n_sw"].float(), rule=lambda w: w["sw_rule"].float(),
        title=lambda w: w["title"].float(), dialog=lambda w: 600 * w["dlg_rate"], path=lambda w: w["path_on"].float(), cue_lie=lambda w: (~w["shine"]).float())
    get.update({f"can_{a}": (lambda i: lambda w: w["can"][:, i].float())(i) for i, a in enumerate(W.ABILITIES)})
    ctx = dict(gap=dict(band1=0.1), ledge=dict(band1=0.5), slope=dict(band1=0.7), bridge=dict(band1=0.3, detour=0.0), drop=dict(band1=0.9),
               detour=dict(band1=0.5, ledge=0.3), switch_far=dict(), entities=dict(band1=0.5, band2=0.5, ledge=0.0), chaser=dict(entities=1.0, band1=0.5, ledge=0.0))
    want = dict(cam=(0, 2), latency=(0, 3), lives=(0, 7), band1=(W.GAP, W.DROP), band2=(W.GAP, W.DROP), entities=(0, 2), balls=(0, 2),
                gap=(0, 1.6), ledge=(0, 1.8), drop=(0.25, None), detour=(0, 1), tank=(0, 1), mirror=(0, 1), indoor=(0, 1), switch_far=(None, None),
                windup=(0.3, 1.5), tex_scale=(None, None), rooms=(1, 3), lookalikes=(0, 6), mobiles=(0, 2), decoys=(0, 2), movers=(0, None),
                containers=(0, None), fences=(0, None), chaser=(0, None), weak=(0, 3), cue=(0, 3), switches=(1, 4), rule=(0, 3))
    assert set(get) | {"ep_len"} == set(W.NAMES)
    seeds = torch.arange(64, device="cuda") + 1000
    for name, lo, hi, kind, _ in W.PARAMS:
        if name == "ep_len":
            continue
        v = []
        for x in (0.0, 1.0):
            env = P.Proc3DEnv(n_envs=64, hw=(8, 8), device="cuda", seed=3)
            env.reset(params=mid(64, **{**ctx.get(name, {}), name: x}), seeds=seeds)
            v.append(get[name](env.telem()["world"]))
        a0, a1 = want.get(name, (lo, hi) if kind in ("lin", "log") else (0, 1))
        assert v[1].mean() > v[0].mean() + 1e-6, name
        for got, ref in ((v[0], a0), (v[1], a1)):
            if ref is not None:
                assert torch.allclose(got, torch.full_like(got, float(ref)), rtol=2e-3, atol=2e-3), (name, got[:4], ref)
    env = P.Proc3DEnv(n_envs=2, hw=(8, 8), device="cuda", seed=3)
    env.reset(params=mid(2, ep_len=torch.tensor([0.0, 1.0])), seeds=seeds[:2])
    assert env.ep_len.tolist() == [48, 36000]
    lo_s, hi_s = [p[1:3] for p in W.PARAMS if p[0] == "turn_slow"][0]
    lo_f, hi_f = [p[1:3] for p in W.PARAMS if p[0] == "turn_fast"][0]
    assert lo_s <= 6 <= hi_s and lo_f <= 25 <= hi_f  # Doom's inner and outer stick-ring turn rates lie inside the box


def test_an_impossible_gap_leaves_a_way_around():
    env = P.Proc3DEnv(n_envs=8, hw=(8, 8), device="cuda", seed=3, episode_len=10_000)
    env.reset(params=mid(8, band1=0.1, gap=1.0, detour=0.0, entities=0.0, can_dash=1.0), seeds=torch.arange(8, device="cuda"))
    w = env.telem()["world"]
    assert w["beyond"][:, 0].all() and w["lane"][:, 0].all()
    zl, zh = w["pit_lo"][:, 0, 1], w["pit_hi"][:, 0, 1]
    lane_z = torch.where(zl > 0.5, zl / 2, (zh + w["depth"]) / 2)
    env.box_on[:, W.GATE] = False
    x0 = w["pit_lo"][:, 0, 0] - 1.0
    for i in range(8):
        place(env, (x0[i].item(), 0.0, lane_z[i].item()), yaw=math.pi / 2, i=i)
    env.ctrl_mode[:], env.cam_kind[:], env.stick_rot[:], env.mirror[:], env.latency[:] = 1, 0, 0.0, 1.0, 0
    fell = torch.zeros(8, dtype=torch.bool, device="cuda")
    for _ in range(30):
        env.step(pad(env, "forward"))
        fell |= env.ev["fall"]
    assert not fell.any() and (env.pos[:, 0] > w["pit_hi"][:, 0, 0] + 0.3).all()


def test_switched_off_abilities_do_nothing():
    env = blank(n=6, cam=0)
    env.ball_on[:, 0], env.ball_pos[:, 0] = True, torch.tensor([0.0, 0.25, 0.8], device="cuda")
    env.can[:] = True
    for i in range(6):
        env.can[i, i] = False
    env.fn_on[:] = torch.stack([env.can[:, 2], env.can[:, 3], env.can[:, 0], env.can[:, 0], env.can[:, 5], env.can[:, 5], env.can[:, 4],
                                torch.ones_like(env.can[:, 0])], 1)
    env.ctrl_mode[:] = 1
    t0 = env.telem()
    run(env, 1, "center", [P.INTERACT, P.JUMP])
    tr = run(env, 6, "forward", [P.CAM_R, P.STRAFE_R, P.DASH])
    t = tr[-1]
    dyaw = (t["yaw"] - t0["yaw"]).abs()
    moved = (t["pos"] - t0["pos"])[:, ::2].norm(dim=-1)
    assert dyaw[0] < 1e-6 and dyaw[1:].min() > 0.3                                                    # turn
    assert moved[1] < 1e-6 and moved[[0, 2, 3, 4, 5]].min() > 0.5                                       # walk
    assert not torch.stack([x["events"]["jump"] for x in tr]).any(0)[2] and env.counts["jump"][[0, 1, 3, 4, 5]].min() >= 1
    assert env.held[3] == -1 and (env.held[[0, 1, 2, 4, 5]] == 0).all()                                 # interact
    sp = torch.stack([x["vel"][:, ::2].norm(dim=-1) for x in tr])[-1]
    assert sp[4] < sp[[2, 5]].min() - 0.5                                                                # dash


def test_strafe_off_and_hold_jump_and_latency():
    env = blank(n=2, cam=0)
    env.ctrl_mode[:] = 1
    env.can[1, 5], env.fn_on[1, 4], env.fn_on[1, 5] = False, False, False
    tr = run(env, 5, "center", [P.STRAFE_R])
    assert tr[-1]["pos"][0, 0].abs() > 0.5 and tr[-1]["pos"][1, ::2].norm() < 1e-6
    env = blank(n=4, cam=0, jump_tap=0.3)
    apex = torch.zeros(4, device="cuda")
    for k in range(14):
        p = torch.zeros(4, 1 + env.nb, dtype=torch.long, device="cuda")
        hold = k < torch.tensor([1, 2, 3, 8], device="cuda")
        p[hold, 1 + env.btn_fn[hold, P.JUMP]] = 1
        env.step(p)
        apex = torch.maximum(apex, env.pos[:, 1])
    assert (apex[:3].diff() > 0.02).all() and abs(apex[-1].item() - 1.2) < 0.05 and apex[0].item() < 0.55 * 1.2, apex
    env = blank(n=4, cam=0)
    env.latency[:] = torch.arange(4, device="cuda")
    first = torch.full((4,), -1, device="cuda")
    for k in range(8):
        env.step(pad(env, "forward"))
        first = torch.where((first < 0) & (env.pos[:, 2] > 1e-4), k, first)
    assert first.tolist() == [0, 1, 2, 3]


def test_tank_turns_at_the_ring_rates_and_lives_regenerate_the_world():
    env = blank(n=2, cam=0)
    env.ctrl_mode[:] = 1
    cells = torch.tensor([[c for c in range(41) if abs(env.stick[c, 0].item() - x) < 1e-6 and abs(env.stick[c, 1].item()) < 1e-6][0] for x in (0.5, 1.0)],
                         device="cuda")
    p = torch.zeros(2, 1 + env.nb, dtype=torch.long, device="cuda")
    p[:, 0] = cells
    y0 = env.yaw.clone()
    env.step(p)
    assert torch.allclose(env.yaw - y0, torch.tensor([0.15, 0.3], device="cuda"), atol=1e-5)
    env = blank(n=2)
    env.lives[:], env.lives_left[:] = 1, 1
    env.lives[1], env.lives_left[1] = 0, 0
    env.health[:] = 0.2
    entity(env, slice(None), 3.0, math.pi)
    box0 = env.box_lo.clone()
    firsts = []
    for _ in range(40):
        firsts.append(env.step(pad(env))[1])
    firsts = torch.stack(firsts)
    assert firsts[:, 0].any() and not firsts[:, 1].any() and torch.equal(env.box_lo[1], box0[1])


def test_four_by_three_frames_and_crib_lifetimes():
    env = P.Proc3DEnv(n_envs=4, hw=(192, 256), device="cuda", seed=2, episode_len=48)
    fr, first = env.reset()
    assert fr.shape == (4, 192, 256, 3) and fr.dtype == torch.uint8
    n_first = 0
    for _ in range(96):
        fr, first = env.step(torch.zeros(4, 1 + env.nb, dtype=torch.long, device="cuda"))
        n_first += int(first.sum())
    assert n_first == 8 and fr.shape == (4, 192, 256, 3)
