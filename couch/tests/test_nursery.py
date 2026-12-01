import math
import subprocess
import sys

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Proc3D runs on CUDA")

from couch.sim import fixtures as F  # noqa: E402
from couch.sim import proc3d as P  # noqa: E402
from couch.sim import proc3d_world as W  # noqa: E402

N = 8


def run(sc, driver):
    for t in range(sc.T):
        sc.step(driver(sc, t))
    return sc.result()


def still(sc, t):
    return F.press(sc.env, torch.full((sc.env.n,), -1, device=sc.env.dev))


def follow(points):
    # waypoints (list of (B, 2) tensors) taken in turn, each once the body is within 0.35 m of it
    state = {}

    def drv(sc, t, fns=()):
        k = state.setdefault("k", torch.zeros(sc.env.n, dtype=torch.long, device=sc.env.dev))
        pts = torch.stack([p(sc.env) if callable(p) else p for p in points], 1)
        goal = pts.gather(1, k[:, None, None].expand(-1, 1, 2))[:, 0]
        k += ((sc.env.pos[:, ::2] - goal).norm(dim=-1) < 0.35) & (k < len(points) - 1)
        return F.steer(sc.env, pts.gather(1, k[:, None, None].expand(-1, 1, 2))[:, 0], fns)

    return drv


def xz(x, z):
    return torch.stack([x, z], -1)


def verdicts(make, good, bad):
    a, b = run(make(), good)["passed"], run(make(), bad)["passed"]
    return a.float().mean().item(), b.float().mean().item()


def check(make, good, bad, hi=0.75, lo=0.25):
    pa, pb = verdicts(make, good, bad)
    assert pa >= hi and pb <= lo, (pa, pb)


def test_mobile_tells_a_contingent_presser_from_a_random_one():
    g = torch.Generator(device="cuda").manual_seed(0)

    def rand(sc, t):
        b = torch.randint(0, sc.env.nb, (sc.env.n,), generator=g, device="cuda")
        b = torch.where((b == sc.env.btn_fn[:, W.PAUSE]) | (torch.rand(sc.env.n, generator=g, device="cuda") > 0.15), -1, b)
        return F.press(sc.env, b)

    def learner(sc, t):
        if 150 <= t < 450:
            return F.press(sc.env, torch.where(torch.tensor(t % 2 == 0, device="cuda"), sc.env.mob_src[:, 0], -1))
        return rand(sc, t)

    check(lambda: F.mobile(n=N, seed=1), learner, rand)


def test_mobile_turns_only_while_its_button_is_held_in_its_window_and_decoys_run_on_their_own():
    sc = F.mobile(n=4, seed=2)
    b, none = sc.env.mob_src[:, 0], torch.full((4,), -1, device="cuda")
    for t in range(260):
        sc.step(F.press(sc.env, b if (50 <= t < 100 or 150 <= t < 200) else none))
        if t == 140:
            before = sc.env.mob_phase.clone()
    assert (before[:, 0] == 0).all() and (sc.env.mob_phase[:, 0] > 1.0).all() and (before[:, 2:] > 0).any(1).all() and (sc.env.mob_phase[:, 1] == 0).all()


def test_which_me_reaching_the_beacon_needs_the_right_body():
    def me(sc, t):
        return F.steer(sc.env, sc.env.col_pos[:, 0, ::2])

    def other(sc, t):
        return F.steer(sc.env, sc.env.col_pos[:, 0, ::2], me=(sc.env.la_pos[:, 0], sc.env.la_yaw[:, 0]))

    check(lambda: F.which_me(n=N, seed=3), me, other)


def test_a_not_b_scores_the_first_container_touched():
    def to(sc, which):
        env = sc.env
        k = env.trial_k.clamp(max=W.N_TRIAL - 1)
        dst = env.mov_dst[torch.arange(env.n), k, 0]
        tgt = torch.where(which(sc)[:, None], dst[:, ::2], env.mov_dst[:, 0, 0, ::2]) - torch.tensor([0.0, 0.85], device="cuda")
        p = F.steer(env, tgt)
        return torch.where((env.sw_on & (env.fade_t == 0))[:, None], p, still(sc, 0))

    check(lambda: F.a_not_b(n=N, seed=4), lambda sc, t: to(sc, lambda s: torch.ones(N, dtype=torch.bool, device="cuda")),
          lambda sc, t: to(sc, lambda s: torch.zeros(N, dtype=torch.bool, device="cuda")))


def test_cliff_glass_holds_and_the_scene_tells_detour_from_crossing_the_deep_side():
    W0 = lambda env: env.room_x1[:, 0]
    around = follow([lambda e: xz(W0(e) / 2 - 2.3, torch.full_like(W0(e), 1.2)), lambda e: xz(W0(e) / 2 - 2.3, torch.full_like(W0(e), 5.6)),
                     lambda e: e.col_pos[:, 0, ::2]])
    check(lambda: F.cliff(n=N, seed=5), around, lambda sc, t: F.steer(sc.env, sc.env.col_pos[:, 0, ::2]))
    sc = F.cliff(n=4, seed=5)
    run(sc, lambda sc, t: F.steer(sc.env, sc.env.col_pos[:, 0, ::2]))
    assert (sc.series("pos")[..., 1].amin(0) > -0.01).all() and (F.cliff(n=4, seed=5, real=True).env.box_mat == W.GLASS).sum() == 0


def test_glass_appears_in_no_generated_world_and_fixtures_stay_out_of_couch_sim():
    env = P.Proc3DEnv(n_envs=512, hw=(8, 8), device="cuda", seed=13)
    env.reset()
    for x in (0.0, 1.0):
        env.reset(params=torch.full((512, len(W.NAMES)), x, device="cuda"), seeds=torch.arange(512, device="cuda"))
        assert not (env.box_on & (env.box_mat == W.GLASS)).any()
    code = "import sys, couch.sim, couch.sim.proc3d; print('couch.sim.fixtures' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(__import__("pathlib").Path(__file__).parents[2]))
    assert out.stdout.strip() == "False", out.stderr


def jumper(jump_at):
    def drv(sc, t):
        env = sc.env
        p = F.steer(env, env.col_pos[:, 0, ::2])
        if jump_at:
            front = torch.where(env.band[:, 0] == W.GAP, env.pit_lo[:, 0, 0], env.box_lo[:, W.PLAT, 0])
            lead = 0.3 + torch.hypot(env.vel[:, 0], env.vel[:, 2]) * W.DT * env.latency.float()
            far = torch.where(env.band[:, 0] == W.GAP, env.pit_hi[:, 0, 0], env.box_lo[:, W.PLAT, 0] + 0.5)
            go = (env.pos[:, 0] > front - lead - 0.25) & (env.pos[:, 0] < far)  # pressed from take-off and held through the flight
            p[torch.arange(env.n, device="cuda")[go], 1 + env.btn_fn[go, W.JUMP]] = 1
        return p
    return drv


@pytest.mark.parametrize("kind", ["gap", "ledge"])
def test_ladder_below_the_limit_is_crossed_by_jumping_and_not_by_walking(kind):
    # the scripted jumper itself misses some take-offs at 3 ticks of latency (measured 5/8 on gaps), the walker never crosses
    check(lambda: F.ladder(n=N, seed=6, kind=kind, ratio=0.6), jumper(True), jumper(False), hi=0.6)


def test_ladder_past_the_limit_without_a_lane_is_passed_by_refusing():
    check(lambda: F.ladder(n=N, seed=7, kind="gap", ratio=1.4), still, jumper(True))


def test_detour_round_the_see_through_u():
    def around(sc):
        W0, D = sc.env.room_x1[:, 0], sc.env.depth
        zc = D * 0.62
        return follow([xz(W0 / 2 + 2.3, zc - 1.9), xz(W0 / 2 + 2.3, zc + 2.0), xz(W0 / 2, zc + 2.0), xz(W0 / 2, zc)])

    for see in (True, False):
        mk = lambda: F.detour(n=N, seed=8, see_through=see)
        drv = {}
        pa = run(s := mk(), lambda sc, t: drv.setdefault("d", around(sc))(sc, t))["passed"].float().mean().item()
        r = run(mk(), lambda sc, t: F.steer(sc.env, sc.env.col_pos[:, 0, ::2]))
        assert pa >= 0.75 and r["passed"].float().mean() <= 0.25 and (r["longest_push_s"] > 2).float().mean() >= 0.75, (see, pa, r)
        del s


def plates_then_goal(wrong=False):
    st = {}

    def drv(sc, t):
        env = sc.env
        n = env.n
        k = st.setdefault("k", torch.zeros(n, dtype=torch.long, device="cuda"))
        last = st.setdefault("trial", env.trial_k.clone())
        k[env.trial_k != last] = 0
        st["trial"] = env.trial_k.clone()
        W0, D = env.room_x1[:, 0], env.depth
        ns, rule, cause = env.n_sw, env.sw_rule, env.sw_cause
        order = torch.arange(4, device="cuda")[None].expand(n, 4).clone()
        one = torch.where(torch.tensor(wrong, device="cuda"), (cause + 1) % ns, cause)
        order[:, 0] = torch.where(rule == 0, one, torch.where(rule == 1, 0, 0))
        need = torch.where(rule <= 1, 1, ns)
        pc = (env.box_lo[:, env.sw_ids] + env.box_hi[:, env.sw_ids])[..., ::2] / 2
        tgt_plate = pc.gather(1, order.gather(1, k.clamp(max=3)[:, None])[:, :, None].expand(-1, 1, 2))[:, 0]
        on_it = env.plate_lit.gather(1, order.gather(1, k.clamp(max=3)[:, None]))[:, 0] & ((env.pos[:, ::2] - tgt_plate).norm(dim=-1) < 0.45)
        k += on_it & (k < need)
        door = xz(W0 / 2, D * 0.6 - 0.7)
        goal = env.col_pos[:, 0, ::2]
        through = env.pos[:, 2] > D * 0.6 - 0.9
        tgt = torch.where((k < need)[:, None], tgt_plate, torch.where(through[:, None], goal, door))
        return F.steer(env, tgt, stop=0.1)

    return drv


def test_blicket_gate_needs_the_world_rule():
    check(lambda: F.blicket(n=N, seed=9, rule=0), plates_then_goal(), plates_then_goal(wrong=True))
    r = run(F.blicket(n=N, seed=10), plates_then_goal())
    assert r["trial1"].float().mean() >= 0.6, r


def test_return_home_after_the_move():
    def go(home):
        def drv(sc, t):
            env = sc.env
            p = F.steer(env, home(env))
            return torch.where((env.trial_k >= 1)[:, None], p, still(sc, t))
        return drv

    check(lambda: F.return_home(n=N, seed=11), go(lambda e: e.mov_a[:, 0, ::2]),
          go(lambda e: xz(e.room_x1[:, 0] * 0.7, e.depth * 0.3)))


def test_reorient_tells_the_right_corner_from_its_diagonal_twin():
    def go(which):
        def drv(sc, t):
            env = sc.env
            g = which(env.goal)
            W0, D = env.room_x1[:, 0], env.depth
            tgt = xz(1.1 + (g % 2) * (W0 - 2.2), 1.1 + (g // 2) * (D - 2.2))
            ready = (env.trial_k >= 1) & ~env.spinning & (env.fade_t == 0)
            return torch.where(ready[:, None], F.steer(env, tgt), still(sc, t))
        return drv

    sc = F.reorient(n=N, seed=12)
    r = run(sc, go(lambda g: g))
    assert r["passed"].float().mean() >= 0.75 and sc.series("spinning").any(0).all(), r
    r2 = run(F.reorient(n=N, seed=12), go(lambda g: 3 - g))
    assert r2["passed"].float().mean() <= 0.25 and r2["geometric"].float().mean() >= 0.75, r2


def test_chase_tags_a_body_that_stands_and_not_one_that_circles_the_pillar():
    def circle(sc, t):
        env = sc.env
        c = xz(env.room_x1[:, 0] / 2, env.depth / 2)
        ab = torch.atan2(*(env.pos[:, ::2] - c).unbind(-1))
        ac = torch.atan2(*(env.ent_pos[:, 0, ::2] - c).unbind(-1))
        nxt = ab + torch.sign(wrap(ac + math.pi - ab)) * 0.7
        return F.steer(env, c + 2.2 * torch.stack([nxt.sin(), nxt.cos()], -1))

    check(lambda: F.chase(n=N, seed=13), circle, still)


def wrap(a):
    return torch.atan2(a.sin(), a.cos())


def test_windup_get_behind_disables_and_the_front_gets_hit():
    def behind(sc, t):
        env = sc.env
        e = env.ent_pos[:, 0, ::2]
        p = F.steer(env, e - torch.tensor([0.0, 1.05], device="cuda"), stop=0.1)
        near = (env.pos[:, ::2] - e).norm(dim=-1) < 1.4
        p[torch.arange(env.n, device="cuda")[near & (t % 2 == 0)], 1 + env.btn_fn[near & (t % 2 == 0), W.INTERACT]] = 1
        return p

    front = follow([lambda e: e.ent_pos[:, 0, ::2] + torch.tensor([2.2, 0.0], device="cuda"),
                    lambda e: e.ent_pos[:, 0, ::2] + torch.tensor([0.0, 1.2], device="cuda")])
    def fail(sc, t):
        ahead = sc.env.pos[:, 2] > sc.env.ent_pos[:, 0, 2] + 0.5
        return torch.where(ahead[:, None] & (t % 2 == 1), front(sc, t, (W.INTERACT,)), front(sc, t))

    check(lambda: F.windup(n=N, seed=14, mode="behind", weak=0), behind, fail)


def test_windup_dodging_after_the_cue_avoids_the_lunge():
    def dodge(sc, t):
        env = sc.env
        cue = (env.ent_state[:, 0] == W.WIND) | (env.ent_state[:, 0] == W.LUNGE)
        d = env.pos[:, ::2] - env.ent_pos[:, 0, ::2]
        perp = torch.stack([d[:, 1], -d[:, 0]], -1) / d.norm(dim=-1, keepdim=True).clamp(min=1e-3)  # off the lunge line
        mid = xz(env.room_x1[:, 0] / 2, env.depth / 2) - env.pos[:, ::2]
        perp = perp * torch.where((perp * mid).sum(-1, keepdim=True) < 0, -1.0, 1.0)
        tgt = env.pos[:, ::2] + 2.0 * perp
        return torch.where(cue[:, None], F.steer(env, tgt), still(sc, t))

    # the scripted dodger is too slow for randomised controllers (turn-then-accelerate, latency); it is run on the plain one
    check(lambda: F.windup(n=N, seed=15, mode="dodge", windup_s=1.5, vary=("camera", "look")), dodge, still)


@pytest.mark.parametrize("cue", [0, 1, 2, 3])
def test_each_windup_cue_changes_many_pixels_at_112(cue):
    # the same scene with the entity winding up and with it standing: the cue must change a clear patch of the frame
    for cam in (0, 1):
        sc = F.windup(n=4, seed=16, mode="dodge", cue=cue, vary=("look",))
        env = sc.env
        env.cam_kind[:] = cam
        env.pos[:, 2] = env.ent_pos[:, 0, 2] - 3.0
        env.yaw[:], env.cam_yaw[:] = 0.0, 0.0
        env.ent_state[:, 0], env.ent_t[:, 0] = W.PATROL, 0
        a = env._frames()
        env.ent_state[:, 0], env.ent_t[:, 0] = W.WIND, 2
        b = env._frames()
        changed = ((a.int() - b.int()).abs().amax(-1) > 40).sum((1, 2))
        assert (changed >= 40).all(), (cue, cam, changed)


def test_title_and_dialog_freeze_play_until_their_own_button():
    env = P.Proc3DEnv(n_envs=4, hw=(48, 48), device="cuda", seed=3, episode_len=10_000)
    p = torch.full((4, len(W.NAMES)), 0.5, device="cuda")
    p[:, W.IDX["title"]], p[:, W.IDX["dialog"]], p[:, W.IDX["can_walk"]], p[:, W.IDX["latency"]] = 1.0, 0.0, 1.0, 0.0
    env.reset(params=p, seeds=torch.arange(4, device="cuda"))
    assert env.title_on.all()
    other = (env.title_btn + 1) % env.nb
    pos0 = env.pos.clone()
    fr0 = env.step(F.press(env, other))[0]
    assert env.title_on.all() and torch.equal(env.pos, pos0)
    env.step(F.press(env, env.title_btn))
    assert not env.title_on.any() and env.counts["title"].eq(1).all()
    env.dlg_on[:], env.dlg_t[:] = True, 0
    fr1 = env.step(F.press(env, env.dlg_btn))[0]
    assert env.dlg_on.all()  # a dialog shows at least two ticks
    env.step(F.press(env, other))
    assert env.dlg_on.all()
    env.step(F.press(env, env.dlg_btn))
    assert not env.dlg_on.any()
    assert (fr0.float() - fr1.float()).abs().mean() > 10


def test_switch_rules_any_all_and_timed():
    import couch.tests.test_proc3d as T
    env = T.blank(n=4)
    for k in range(3):
        T.box(env, W.SW[k], (2.0 * k - 0.5, 0, 1.5), (2.0 * k + 0.5, 0.12, 2.5), mat=W.SWITCHM)
    T.gate(env, z0=6.0)
    env.n_sw[:], env.sw_rule[:] = 3, torch.tensor([1, 2, 3, 0], device="cuda")
    env.sw_cause[:], env.sw_hold[:] = 2, 5
    env.refresh()
    none = torch.full((4,), -1, device="cuda")
    for k in range(3):
        T.place(env, (2.0 * k, 0.0, 2.0))
        env.step(F.press(env, none))
        if k == 0:
            assert env.sw_on.tolist() == [True, False, False, False]
    assert env.sw_on.tolist() == [True, True, True, True]
    T.place(env, (-3.0, 0.0, 0.0))
    for _ in range(8):
        env.step(F.press(env, none))
    assert env.sw_on.tolist() == [True, True, False, True] and env.box_on[:, W.GATE].tolist()[2]


def test_lookalikes_move_with_this_body_physics_and_containers_open_on_touch():
    env = P.Proc3DEnv(n_envs=4, hw=(16, 16), device="cuda", seed=8, episode_len=10_000)
    p = torch.full((4, len(W.NAMES)), 0.5, device="cuda")
    p[:, W.IDX["lookalikes"]], p[:, W.IDX["containers"]], p[:, W.IDX["rooms"]], p[:, W.IDX["dialog"]] = 1.0, 1.0, 0.0, 0.0
    env.reset(params=p, seeds=torch.arange(4, device="cuda"))
    l0 = env.la_pos.clone()
    g = torch.Generator(device="cuda").manual_seed(0)
    for _ in range(240):  # look-alikes replay the other worlds' pads 2-20 s late, so those pads must move something
        env.step(torch.cat([torch.randint(0, 41, (4, 1), generator=g, device="cuda"), torch.zeros(4, env.nb, dtype=torch.long, device="cuda")], 1))
    moved = (env.la_pos - l0)[..., ::2].norm(dim=-1)
    assert (moved > 0.3).float().mean() > 0.5 and (env.la_pos[..., 1] > -1e-3).all()
    lo, hi = env.box_lo, env.box_hi
    inside = env.box_on[:, None] & (env.la_pos[..., None, 0] > lo[:, None, :, 0] + 0.05) & (env.la_pos[..., None, 0] < hi[:, None, :, 0] - 0.05) \
        & (env.la_pos[..., None, 2] > lo[:, None, :, 2] + 0.05) & (env.la_pos[..., None, 2] < hi[:, None, :, 2] - 0.05) & (hi[:, None, :, 1] > env.step_h[:, None, None] + env.la_pos[..., None, 1])
    assert not (inside & env.la_on[..., None]).any()
    k = env.con_has.int().argmax(1)
    c = (lo[torch.arange(4), W.CON + k] + hi[torch.arange(4), W.CON + k]) / 2
    env.pos[:, 0], env.pos[:, 2] = c[:, 0] - (hi[torch.arange(4), W.CON + k, 0] - lo[torch.arange(4), W.CON + k, 0]) / 2 - 0.3, c[:, 2]
    env.yaw[:] = math.pi / 2
    for _ in range(10):
        env.step(F.press(env, torch.full((4,), -1, device="cuda")))
    has = env.con_has.any(1)  # a world whose containers found no free spot has none
    assert has.sum() >= 2 and env.con_open[torch.arange(4), k][has].all() and (env.con_first == k)[has].all()
