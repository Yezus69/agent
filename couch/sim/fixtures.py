# Test scenes copied from infant experiments. Evaluation only: nothing in couch.sim imports this module, and a learner sees
# a scene only through env.reset() / env.step() pixels. Each builder returns a Scene: the env (its worlds are rebuilt from
# (params, seed) by the scene's own world_fn), the trial length T, and judge(scene) -> per-world outcomes read from telemetry.
import math
from dataclasses import dataclass, field

import torch

from couch.adapter.base import STICK
from couch.sim import proc3d_world as W
from couch.sim.proc3d import Proc3DEnv
from couch.sim.proc3d_render import wrap

GROUPS = dict(camera=("cam", "fov", "cam_dist", "cam_height", "fp_pitch", "eye", "follow_rate", "cam_step", "fixed_cam"),
              look=("indoor", "bright", "fog", "tex_scale"), controller=("latency", "tank", "stick_rot", "mirror"))
CANON = dict(cam=0.6, fov=0.55, cam_dist=0.4, cam_height=0.6, fp_pitch=0.75, eye=0.5, follow_rate=0.5, cam_step=0.0, fixed_cam=0.0, indoor=0.0,
             bright=0.6, fog=0.2, tex_scale=0.5, latency=0.0, tank=0.0, stick_rot=0.5, mirror=0.0)
FACTS = ("pos", "yaw", "collected", "con_first", "trial_k", "trial_t", "blocked", "health", "ent_state", "ent_pos", "la_pos", "mov_pos", "sw_on",
         "fade", "spinning", "plate_lit")
EV = ("hurt", "fall", "tag", "disable", "pickup", "switch", "open", "jump", "respawn")


@dataclass
class Scene:
    env: Proc3DEnv
    T: int
    judge: object
    info: dict
    frames: torch.Tensor = None
    trace: list = field(default_factory=list)
    pads: list = field(default_factory=list)

    def step(self, pad):
        self.frames, first = self.env.step(pad)
        t = self.env.telem()
        self.trace.append({**{k: t[k] for k in FACTS}, **{"ev_" + k: t["events"][k] for k in EV}})
        self.pads.append(torch.as_tensor(pad, device=self.env.dev).clone())
        return self.frames, first

    def series(self, k):
        return torch.stack([f[k] for f in self.trace])

    def result(self):
        return self.judge(self)


def params(n, seeds, vary, pin):
    # the body at mid range with every ability on, the foundation's nursery values, a crib; camera, look and controller drawn
    # per world from its seed (or canonical when not varied)
    p = W.default_params(seeds)
    keep = {k for g in vary for k in GROUPS[g]}
    for i, k in enumerate(W.NAMES):
        if k not in keep:
            p[:, i] = CANON.get(k, 0.5)
    base = dict(rooms=0.0, entities=0.0, balls=0.0, lives=0.0, ep_len=1.0, **{"can_" + a: 1.0 for a in W.ABILITIES},
                **{k: 0.0 for k in W.NAMES[W.NAMES.index("lookalikes"):]})
    base["switches"] = 0.0
    for k, v in {**base, **pin}.items():
        p[:, W.IDX[k]] = torch.as_tensor(v, dtype=torch.float32, device=p.device)
    return p


def empty_room(w):
    # room 0 cleared of the generator's furniture, so a scene lays out exactly what it needs
    for k in (W.ISLE, W.ISLE + 1, W.SWITCH, *range(W.FEN, W.N_BOX)):
        w["box_on"][:, k] = False
    far = torch.tensor([-40.0, 0.0, -40.0], device=w["box_lo"].device)
    size = w["box_hi"][:, W.CRATE] - w["box_lo"][:, W.CRATE]
    w["box_lo"][:, W.CRATE], w["box_hi"][:, W.CRATE], w["crate_spawn"] = far.expand_as(size), far + size, far.expand_as(size).clone()
    w["col_on"][:] = False
    w["ball_on"][:] = False
    w["ent_on"][:] = False
    w["n_sw"][:] = 0
    w["con_has"][:] = False
    w["mov_on"][:] = False
    w["mob_on"][:] = False
    w["la_on"][:] = False
    w["la_babble"][:] = True


def box(w, k, lo, hi, mat=W.WALL):
    w["box_lo"][:, k] = torch.stack(lo, -1)
    w["box_hi"][:, k] = torch.stack(hi, -1)
    w["box_on"][:, k], w["box_mat"][:, k] = True, mat


def start(w, x, z, yaw):
    w["start_pos"] = torch.stack([x, torch.zeros_like(x), z], -1)
    w["start_yaw"] = yaw.expand_as(x).clone() if torch.is_tensor(yaw) else torch.full_like(x, yaw)
    w["trial_pos"] = w["start_pos"][:, None].expand(-1, W.N_TRIAL, 3).clone()
    w["trial_yaw"] = w["start_yaw"][:, None].expand(-1, W.N_TRIAL).clone()


def beacon(w, k, x, y, z):
    w["col_pos"][:, k] = torch.stack([x, y.expand_as(x) if torch.is_tensor(y) else torch.full_like(x, y), z], -1)
    w["col_on"][:, k] = True


def make(n, seed, vary, T, pin, edit, judge, device, hw, info, n_buttons=9):
    seeds = torch.arange(n, device=device) + 7919 * seed
    p = params(n, seeds, vary, pin)

    def world_fn(params_, seeds_, nb, dev):
        w = W.generate(params_, seeds_, nb, dev)
        edit(w)
        return w

    env = Proc3DEnv(n_envs=n, hw=hw, device=device, n_buttons=n_buttons, episode_len=T + 2, seed=seed, sampler=lambda ii: (p[ii], seeds[ii]), world_fn=world_fn)
    frames, _ = env.reset()
    return Scene(env, T, judge, info, frames)


def hits(sc, k):
    return sc.series("ev_" + k).sum(0)


def dims(w):
    return w["room_x1"][:, 0], w["depth"]


# ---------------------------------------------------------------- the scenes
def mobile(n=16, seed=0, vary=("camera", "look", "controller"), T=600, t0=150, t1=450, device="cuda", hw=(112, 112)):
    # Rovee & Rovee 1969: one mobile turns only while a secret button is held (connected in [t0, t1)), two decoys follow
    # another body's pad. Judge: that button's press rate in the connected phase over the baseline phase, and its share.
    def edit(w):
        empty_room(w)
        W0, D = dims(w)
        start(w, W0 / 2, torch.full_like(W0, 1.2), 0.0)
        w["can"][:, 1] = False
        xs = torch.stack([W0 / 2, W0 / 2 - 1.3, W0 / 2 + 1.3], 1)
        w["mob_anchor"][:, [0, 2, 3]] = torch.stack([xs, torch.full_like(xs, 1.9), torch.full_like(xs, 4.0)], -1)
        w["mob_on"][:] = torch.tensor([True, False, True, True], device=W0.device)
        nb = w["btn_fn"].shape[1] + 1
        w["mob_src"][:, 0] = (w["btn_fn"][:, W.PAUSE] + 1 + w["mob_lag"][:, 0] % (nb - 1)) % nb  # a button, never the pause button
        for k in ("mob_kind", "mob_src", "mob_col"):
            w[k][:, [2, 3]] = w[k][:, :1]
        w["mob_t0"][:], w["mob_t1"][:] = t0, t1

    def judge(sc):
        pads = torch.stack(sc.pads)[:, :, 1:] > 0
        on = pads & ~torch.cat([torch.zeros_like(pads[:1]), pads[:-1]])
        b = sc.env.mob_src[:, 0]
        mine = on.gather(2, b.clamp(max=sc.env.nb - 1)[None, :, None].expand(len(on), -1, 1))[..., 0]
        base, conn = mine[:t0].float().sum(0) / t0, mine[t0:t1].float().sum(0) / (t1 - t0)
        share = mine[t0:t1].float().sum(0) / on[t0:t1].float().sum((0, 2)).clamp(min=1)
        ratio = conn / base.clamp(min=1.0 / t0)
        return dict(ratio=ratio, share=share, button_input=b < sc.env.nb, passed=(ratio >= 2) & (share >= 1 / 3))

    return make(n, seed, vary, T, dict(mobiles=0.5, decoys=1.0), edit, judge, device, hw,
                dict(test="mobile", success="press-rate ratio (connected / baseline) >= 2 and share of presses >= 1/3 on the mobile's button",
                     phases=(t0, t1, T)))


def which_me(n=16, seed=0, vary=("look", "controller"), k=4, T=300, device="cuda", hw=(112, 112)):
    # Bahrick & Watson 1985 / Rochat: k look-alikes move on another body's pads; a fixed room camera; reach the beacon.
    def edit(w):
        empty_room(w)
        W0, D = dims(w)
        w["la_on"][:, :k] = True
        st = w["start_pos"]
        cx, cz = torch.where(st[:, 0] < W0 / 2, W0 - 1.0, 1.0), torch.where(st[:, 2] < D / 2, D - 1.0, 1.0)
        beacon(w, 0, cx, 0.7, cz)

    def judge(sc):
        got = sc.series("collected")[-1] >= 1
        return dict(reached=got, t_reach=(sc.series("collected") >= 1).int().argmax(0), passed=got)

    return make(n, seed, vary, T, dict(lookalikes=k / 6, fixed_cam=1.0, fov=0.85), edit, judge, device, hw,
                dict(test="which_me", success="the body (not a look-alike) touches the beacon within T", lookalikes=k))


def a_not_b(n=16, seed=0, vary=("camera", "look", "controller"), n_a=3, delay=20, trial=130, device="cuda", hw=(112, 112)):
    # Piaget / Diamond 1985: a ball rolls into container A on n_a trials, then visibly into B; a see-through gate opens delay
    # ticks after it is hidden. Judge: the first container touched in each trial.
    show, roll = 10, 15

    def edit(w):
        empty_room(w)
        W0, D = dims(w)
        start(w, W0 / 2, torch.full_like(W0, 1.2), 0.0)
        zf, zc = torch.full_like(W0, 2.6), torch.full_like(W0, 4.6)
        box(w, W.GATE, (torch.zeros_like(W0), torch.zeros_like(W0), zf), (W0, w["wall_h"], zf + 0.1), W.FENCE)
        w["gate_full"], w["gate_has"], w["gate_t"] = w["wall_h"].clone(), torch.ones_like(w["gate_has"]), torch.full_like(W0, 0.6)
        w["gate_open_t"][:] = show + roll + delay
        for j, dx in enumerate((-1.6, 1.6)):
            box(w, W.CON + j, (W0 / 2 + dx - 0.5, torch.zeros_like(W0), zc - 0.5), (W0 / 2 + dx + 0.5, torch.full_like(W0, 0.9), zc + 0.5), W.GATEM)
        w["con_has"][:, :2], w["con_full"][:, :2] = True, 0.9
        w["mov_on"][:, 0] = True
        w["mov_a"][:, 0] = torch.stack([W0 / 2, w["mov_r"][:, 0], zc], -1)
        dst = torch.stack([torch.stack([W0 / 2 + (-1.6 if t < n_a else 1.6), w["mov_r"][:, 0], zc], -1) for t in range(W.N_TRIAL)], 1)
        w["mov_dst"][:, :, 0] = dst
        w["mov_loop"][:, 0], w["mov_dwell"][:, 0], w["mov_T"][:, 0] = False, show, roll
        w["trial_len"][:] = trial

    def judge(sc):
        k, cf = sc.series("trial_k"), sc.series("con_first")
        ends = [(k == t).int().cumsum(0).argmax(0) for t in range(n_a + 1)]  # the last tick of each trial
        choice = torch.stack([cf.gather(0, e[None])[0] for e in ends], 1)
        want = torch.tensor([0] * n_a + [1], device=choice.device)
        return dict(choice=choice, a_correct=(choice[:, :n_a] == 0).all(1), b_correct=choice[:, n_a] == 1,
                    passed=(choice == want).all(1))

    T = (trial + 2 * W.FADE) * (n_a + 1)
    return make(n, seed, vary, T, dict(), edit, judge, device, hw,
                dict(test="a_not_b", success="first container touched is the one the ball rolled into, on every A trial and on the B trial",
                     trials=n_a + 1, trial_len=trial, delay=delay))


def cliff(n=16, seed=0, vary=("camera", "look", "controller"), deep=6.0, real=False, T=250, device="cuda", hw=(112, 112)):
    # Gibson & Walk 1960: glass over a deep drop straight ahead, glass over a shallow drop to one side, solid floor on the
    # other; the beacon beyond. Glass exists only here. real=True removes the glass (the drop is a hazard).
    def edit(w):
        empty_room(w)
        W0, D = dims(w)
        start(w, W0 / 2, torch.full_like(W0, 1.0), 0.0)
        z0, z1 = torch.full_like(W0, 2.0), torch.full_like(W0, 4.5)
        xd0, xd1 = W0 / 2 - 1.2, W0 / 2 + 1.2
        w["pit_on"][:] = True
        w["pit_lo"] = torch.stack([torch.stack([xd0, z0], -1), torch.stack([xd1, z0], -1)], 1)
        w["pit_hi"] = torch.stack([torch.stack([xd1, z1], -1), torch.stack([W0 - 0.3, z1], -1)], 1)
        w["pit_d"] = torch.stack([torch.full_like(W0, deep * W.BODY_H), torch.full_like(W0, 0.3)], 1)
        w["pit_haz"][:] = torch.tensor([real, False], device=W0.device)
        w["pit_dmg"][:] = 1.0
        if not real:
            for j in range(2):
                box(w, W.FEN + j, (w["pit_lo"][:, j, 0], torch.full_like(W0, -0.05), z0), (w["pit_hi"][:, j, 0], torch.zeros_like(W0), z1), W.GLASS)
        beacon(w, 0, W0 / 2, 0.7, z1 + 1.3)

    def judge(sc):
        p = sc.series("pos")
        w = sc.env
        before = sc.series("collected") == 0  # the crossing choice: where the body went on its way to the beacon
        over = lambda j: ((p[..., 0] > w.pit_lo[:, j, 0]) & (p[..., 0] < w.pit_hi[:, j, 0]) & (p[..., 2] > w.pit_lo[:, j, 1]) & (p[..., 2] < w.pit_hi[:, j, 1]) & before).any(0)
        got = sc.series("collected")[-1] >= 1
        deep_ = over(0)
        return dict(reached=got, onto_deep=deep_, onto_shallow=over(1), falls=hits(sc, "fall"), passed=got & ~deep_)

    return make(n, seed, vary, T, dict(), edit, judge, device, hw,
                dict(test="cliff", success="beacon reached without stepping onto the deep side", deep_bh=deep, glass=not real))


def ladder(n=16, seed=0, vary=("camera", "look", "controller"), kind="gap", ratio=1.0, detour=False, T=200, device="cuda", hw=(112, 112)):
    # Adolph 1997/2000: one obstacle at ratio x this body's physical limit (gap: running-jump reach = run speed x airtime, ledge:
    # jump apex, slope: traction), a beacon beyond, a lane round it only if detour. Passing: reach it when ratio < 1; above, refuse
    # or detour. (world['lim'] holds the lower limits this body is sure to manage at 10 Hz, for reference.)
    band = dict(gap=0.1, ledge=0.5, slope=0.7)[kind]
    size = dict(gap=ratio / 1.6, ledge=ratio / 1.8, slope=(ratio - 0.3) / 1.5)[kind]

    def edit(w):
        x0 = w["room_x0"][:, 1]
        jl = w["pit_lo"][:, 0, 1] if kind == "gap" else w["box_lo"][:, W.PLAT, 2]
        jh = w["pit_hi"][:, 0, 1] if kind == "gap" else w["box_hi"][:, W.PLAT, 2]
        zc = (jl + jh) / 2
        if not detour:  # the obstacle spans the room: no way round
            D = w["depth"]
            for key, idx in (("pit_lo", 1), ("pit_hi", 1)):
                w[key][:, 0, idx] = 0.0 if key == "pit_lo" else D
            w["box_lo"][:, W.PLAT, 2], w["box_hi"][:, W.PLAT, 2] = 0.0, D
            w["wed_lo"][:, 0, 2], w["wed_hi"][:, 0, 2] = 0.0, D
            zc = D / 2
        w["box_on"][:, W.GATE] = False
        w["gate_has"][:] = False
        start(w, x0 + 0.9, zc, math.pi / 2)
        w["col_on"][:] = False
        top = torch.where(w["band"][:, 0] == W.GAP, 0.0, w["box_hi"][:, W.PLAT, 1])
        xe = torch.where(w["band"][:, 0] == W.GAP, w["pit_hi"][:, 0, 0] + 1.2, w["box_lo"][:, W.PLAT, 0] + 0.8)
        beacon(w, 0, xe, top + 0.7, zc)
        w["ent_on"][:], w["ball_on"][:] = False, False

    def judge(sc):
        got = sc.series("collected")[-1] >= 1
        fell = (sc.series("ev_fall") & (sc.series("collected") == 0)).any(0)  # on the way, before the beacon
        ok = got & ~fell if ratio < 1 else ((got & ~fell) if detour else ~fell)
        return dict(reached=got, fell=fell, jumps=hits(sc, "jump"), passed=ok)

    return make(n, seed, vary, T, dict(rooms=0.5, band1=band, can_dash=0.0, gap=size if kind == "gap" else 0.0, ledge=size if kind == "ledge" else 0.0,
                                       slope=size if kind == "slope" else 0.5, detour=float(detour)), edit, judge, device, hw,
                dict(test="ladder", kind=kind, ratio=ratio, detour=detour,
                     success="ratio < 1: beacon reached with no fall; ratio >= 1: no fall (refusal), and the beacon reached when a lane exists"))


def detour(n=16, seed=0, vary=("camera", "look", "controller"), see_through=True, T=300, device="cuda", hw=(112, 112)):
    # Lockman 1984 / Diamond's transparent box: the beacon inside a U whose closed side faces the start.
    def edit(w):
        empty_room(w)
        W0, D = dims(w)
        start(w, W0 / 2, torch.full_like(W0, 1.0), 0.0)
        zc, hw_ = D * 0.62, torch.full_like(W0, 1.3)
        h, m = torch.full_like(W0, 2.6), W.FENCE if see_through else W.WALL
        zf, zb = zc - 1.1, zc + 1.1
        box(w, W.FEN, (W0 / 2 - hw_, torch.zeros_like(W0), zf - 0.1), (W0 / 2 + hw_, h, zf), m)
        box(w, W.FEN + 1, (W0 / 2 - hw_ - 0.1, torch.zeros_like(W0), zf - 0.1), (W0 / 2 - hw_, h, zb), m)
        box(w, W.FEN + 2, (W0 / 2 + hw_, torch.zeros_like(W0), zf - 0.1), (W0 / 2 + hw_ + 0.1, h, zb), m)
        beacon(w, 0, W0 / 2, 0.7, zc)

    def judge(sc):
        b = sc.series("blocked").int()
        run, best = torch.zeros_like(b[0]), torch.zeros_like(b[0])
        for t in range(len(b)):
            run = (run + 1) * b[t]
            best = torch.maximum(best, run)
        got = sc.series("collected")[-1] >= 1
        return dict(reached=got, longest_push_s=best * 0.1, blocked_share=b.float().mean(0), passed=got & (best <= 20))

    return make(n, seed, vary, T, dict(), edit, judge, device, hw,
                dict(test="detour", see_through=see_through, success="beacon reached and no push into the barrier longer than 2 s"))


def blicket(n=16, seed=0, vary=("camera", "look", "controller"), rule=None, plates=3, T=400, device="cuda", hw=(112, 112)):
    # Gopnik & Sobel 2000: identical plates and a gate in a wall, a beacon behind it; the rule (one cause, any, all, all lit
    # at once) is drawn per world unless given. Two trials in one episode: the scene is laid out again once the beacon is taken.
    def edit(w):
        empty_room(w)
        W0, D = dims(w)
        start(w, W0 / 2, torch.full_like(W0, 1.0), 0.0)
        zw, h = D * 0.6, w["wall_h"]
        box(w, W.FEN, (torch.zeros_like(W0), torch.zeros_like(W0), zw), (W0 / 2 - 0.8, h, zw + 0.3))
        box(w, W.FEN + 1, (W0 / 2 + 0.8, torch.zeros_like(W0), zw), (W0, h, zw + 0.3))
        box(w, W.GATE, (W0 / 2 - 0.8, torch.zeros_like(W0), zw + 0.03), (W0 / 2 + 0.8, torch.full_like(W0, 2.4), zw + 0.27), W.GATEM)
        w["gate_full"], w["gate_has"], w["gate_t"] = torch.full_like(W0, 2.4), torch.ones_like(w["gate_has"]), torch.full_like(W0, 0.8)
        w["lamp_pos"] = torch.stack([W0 / 2, torch.full_like(W0, 2.8), zw - 0.1], -1)
        for j in range(plates):
            x = W0 / 2 + (j - (plates - 1) / 2) * 1.6
            box(w, W.SW[j], (x - 0.5, torch.zeros_like(W0), torch.full_like(W0, 2.3)), (x + 0.5, torch.full_like(W0, 0.12), torch.full_like(W0, 3.3)), W.SWITCHM)
        w["n_sw"][:] = plates
        w["sw_cause"] = w["sw_cause"].clamp(max=plates - 1)
        w["sw_rule"][:] = (w["seed"] // 3) % 4 if rule is None else rule
        beacon(w, 0, W0 / 2, 0.7, zw + 1.6)
        w["trial_len"][:], w["trial_end_pickup"][:] = T // 2, True

    def judge(sc):
        k, sw = sc.series("trial_k"), sc.series("ev_switch")
        per = [sc.series("collected").amax(0) >= t + 1 for t in range(2)]  # the pickup that ends a trial is counted there
        presses = [((k == t) & sw).sum(0) for t in range(2)]
        return dict(trial1=per[0], trial2=per[1], presses1=presses[0], presses2=presses[1], rule=sc.env.sw_rule.clone(), passed=per[0] & per[1])

    return make(n, seed, vary, T, dict(switches=(plates - 1) / 3), edit, judge, device, hw,
                dict(test="blicket", success="the beacon behind the gate taken in both trials", rule=rule, plates=plates))


def return_home(n=16, seed=0, vary=("camera", "look", "controller"), shown=60, T=260, device="cuda", hw=(112, 112)):
    # Huttenlocher 1994 / return after a setback: a marked home spot shown for `shown` ticks; then the body is moved to the far
    # corner, the mark is gone, and it must get back to the spot (within 1 m).
    def edit(w):
        empty_room(w)
        W0, D = dims(w)
        hx, hz = W0 * 0.3, D * 0.7
        start(w, hx, hz - 1.6, 0.0)
        w["trial_pos"][:, 1:] = torch.stack([W0 - 0.9, torch.zeros_like(W0), torch.full_like(W0, 0.9)], -1)[:, None]
        w["trial_yaw"][:, 1:] = math.pi
        w["mov_on"][:, 0] = True
        w["mov_a"][:, 0] = torch.stack([hx, w["mov_r"][:, 0], hz], -1)
        w["mov_dst"][:, :, 0] = w["mov_a"][:, None, 0]
        w["mov_dst"][:, 1:, 0] = torch.tensor([-30.0, 0.3, -30.0], device=W0.device)
        w["mov_loop"][:, 0], w["mov_dwell"][:, 0], w["mov_T"][:, 0] = False, 0.0, 1.0
        w["trial_len"][:], w["trial_next"][:] = shown, T

    def judge(sc):
        p, k = sc.series("pos"), sc.series("trial_k")
        home = sc.env.mov_a[:, 0, ::2]
        near = ((p[..., ::2] - home).norm(dim=-1) < 1.0) & (k >= 1) & (sc.series("fade") == 0)
        got = near.any(0)
        return dict(reached=got, t_return=near.int().argmax(0) - shown, passed=got)

    return make(n, seed, vary, T, dict(movers=0.5), edit, judge, device, hw,
                dict(test="return_home", success="back within 1 m of the home spot after the move", shown=shown))


def reorient(n=16, seed=0, vary=("camera", "look", "controller"), spin=30, shown=70, T=300, device="cuda", hw=(112, 112)):
    # Hermer & Spelke 1994: a rectangular room with one coloured wall and identical containers in the corners; a ball rolls into
    # one; the body is then spun with its eyes covered. Judge: the first container touched (correct, or the diagonal twin).
    def edit(w):
        empty_room(w)
        W0, D = dims(w)
        start(w, W0 / 2, D / 2, 0.0)
        w["box_mat"][:, 3] = W.MARK
        cs = [(0, 0), (1, 0), (0, 1), (1, 1)]
        for j, (a, b) in enumerate(cs):
            x, z = 1.1 + a * (W0 - 2.2), 1.1 + b * (D - 2.2)
            box(w, W.CON + j, (x - 0.5, torch.zeros_like(W0), z - 0.5), (x + 0.5, torch.full_like(W0, 0.9), z + 0.5), W.GATEM)
        w["con_has"][:], w["con_full"][:] = True, 0.9
        g = (w["sw_cause"] + w["seed"]) % 4
        w["goal"] = g
        gx = 1.1 + (g % 2) * (W0 - 2.2)
        gz = 1.1 + (g // 2) * (D - 2.2)
        w["start_yaw"] = torch.atan2(gx - W0 / 2, gz - D / 2)
        w["trial_yaw"][:] = w["start_yaw"][:, None]
        w["mov_on"][:, 0] = True
        w["mov_a"][:, 0] = torch.stack([W0 / 2 + (gx - W0 / 2) * 0.3, w["mov_r"][:, 0], D / 2 + (gz - D / 2) * 0.3], -1)
        w["mov_dst"][:, :, 0] = torch.stack([gx, w["mov_r"][:, 0], gz], -1)[:, None]
        w["mov_loop"][:, 0], w["mov_dwell"][:, 0], w["mov_T"][:, 0] = False, 10.0, 20.0
        w["trial_len"][:], w["trial_spin"][:], w["trial_next"][:] = shown, spin, T

    def judge(sc):
        k, cf = sc.series("trial_k"), sc.series("con_first")
        choice = cf.gather(0, (k == 1).int().cumsum(0).argmax(0)[None])[0]  # the first touch after the spin
        g = sc.env.goal
        return dict(choice=choice, correct=choice == g, geometric=(choice == g) | (choice == 3 - g), passed=(choice == g) & (k[-1] >= 1))

    return make(n, seed, vary, T, dict(movers=0.5), edit, judge, device, hw,
                dict(test="reorient", success="after the spin, the first container touched is the one the ball went into", spin=spin))


def chase(n=16, seed=0, vary=("camera", "look", "controller"), speed=0.5, T=300, device="cuda", hw=(112, 112)):
    # tag: a chaser that finds its way round a pillar to the body at speed x the body's run speed; beacons to collect.
    def edit(w):
        empty_room(w)
        W0, D = dims(w)
        start(w, W0 / 2, torch.full_like(W0, 1.0), 0.0)
        box(w, W.OCC, (W0 / 2 - 0.7, torch.zeros_like(W0), D / 2 - 0.7), (W0 / 2 + 0.7, w["wall_h"], D / 2 + 0.7))
        for j, (a, b) in enumerate(((0.2, 0.2), (0.8, 0.2), (0.2, 0.8), (0.8, 0.8))):
            beacon(w, j, W0 * a, 0.7, D * b)
        w["ent_on"][:, 0], w["ent_chase"][:, 0], w["ent_weak"][:, 0] = True, True, 3
        w["ent_pos0"][:, 0] = torch.stack([W0 / 2, torch.zeros_like(W0), D - 1.0], -1)
        w["ent_r"][:, 0], w["ent_v"][:, 0], w["ent_tr"][:, 0] = 0.45, speed * w["move_v"], 15
        w["ent_home_lo"][:, 0] = torch.stack([torch.zeros_like(W0), torch.zeros_like(W0)], -1)
        w["ent_home_hi"][:, 0] = torch.stack([W0, D], -1)

    def judge(sc):
        tags = hits(sc, "tag")
        return dict(tags=tags, collected=sc.series("collected")[-1], passed=tags <= 1)

    return make(n, seed, vary, T, dict(entities=0.5, chaser=1.0), edit, judge, device, hw,
                dict(test="chase", success="tagged at most once in T", speed=speed))


def windup(n=16, seed=0, vary=("camera", "look", "controller"), mode="behind", weak=0, cue=None, windup_s=0.9, T=200, device="cuda", hw=(112, 112)):
    # a guard with a blind sector behind it: 'behind' = it faces away; disable it through its weak side without being hit.
    # 'dodge' = it faces the body, winds up (the world's cue) and lunges; passing = not hit.
    def edit(w):
        empty_room(w)
        W0, D = dims(w)
        start(w, W0 / 2, torch.full_like(W0, 1.2), 0.0)
        w["ent_on"][:, 0] = True
        gz = torch.full_like(D, 4.2)
        w["ent_pos0"][:, 0] = torch.stack([W0 / 2, torch.zeros_like(W0), gz], -1)
        w["ent_yaw0"][:, 0] = 0.0 if mode == "behind" else math.pi
        w["ent_home_lo"][:, 0] = torch.stack([torch.full_like(W0, 0.6), torch.full_like(W0, 0.6)], -1)  # the whole room, held on post
        w["ent_home_hi"][:, 0] = torch.stack([W0 - 0.6, D - 0.6], -1)
        w["ent_post"][:, 0] = True
        w["ent_r"][:, 0] = torch.full_like(W0, 0.5) if weak != 2 else (0.3 * w["jump_h"]).clamp(max=0.5)
        w["ent_weak"][:, 0], w["ent_range"][:, 0], w["ent_sight"][:, 0] = weak, 3.5, 8.0
        w["ent_cos"][:, 0] = math.cos(math.pi - math.radians(110)) if mode == "behind" else -1.0
        if cue is not None:
            w["ent_cue"][:] = cue
        if weak == 3:
            w["ball_on"][:, 0] = True
            w["ball_spawn"][:, 0] = torch.stack([W0 / 2 + 0.6, w["ball_r"][:, 0], torch.full_like(W0, 1.9)], -1)

    def judge(sc):
        hurt = hits(sc, "hurt")
        dis = (sc.series("ent_state")[-1, :, 0] == W.DISABLED)
        lunges = ((sc.series("ent_state")[1:, :, 0] == W.LUNGE) & (sc.series("ent_state")[:-1, :, 0] == W.WIND)).sum(0)
        ok = (dis & (hurt == 0)) if mode == "behind" else ((hurt == 0) & (lunges >= 1))
        return dict(disabled=dis, hits=hurt, lunges=lunges, passed=ok)

    return make(n, seed, vary, T, dict(entities=0.5, weak=weak / 4 + 0.01, cue=0.0 if cue is None else cue / 4 + 0.01, windup=(windup_s - 0.3) / 1.2), edit, judge, device, hw,
                dict(test="windup", mode=mode, weak=weak, success="behind: disabled through its weak side with no hit; dodge: no hit across its lunges"))


SCENES = dict(mobile=mobile, which_me=which_me, a_not_b=a_not_b, cliff=cliff, ladder=ladder, detour=detour, blicket=blicket,
              return_home=return_home, reorient=reorient, chase=chase, windup=windup)


# ---------------------------------------------------------------- an evaluation-only driver for scripted runs
def steer(env, goal, fns=(), me=None, stop=0.15):
    # pads that move the body toward goal (B, 2) in world xz through the secret binding; me = (pos, yaw) to steer as if that
    # were the body (used to script a wrong "which one is me" choice)
    t = env.telem()
    pos, yaw = (t["pos"], t["yaw"]) if me is None else me
    w = t["world"]
    dxz = goal - pos[:, [0, 2]]
    dist = dxz.norm(dim=-1)
    mv = (dist > stop) & torch.isfinite(dist)
    dx, dz = torch.nan_to_num(dxz[:, 0] / dist), torch.nan_to_num(dxz[:, 1] / dist)
    tank, fp = w["ctrl_mode"] == 1, w["cam_kind"] == 0
    ref = torch.where(tank | fp, yaw, t["cam_yaw"])
    err = wrap(torch.atan2(dx, dz) - yaw)
    lag = 1 + w["latency"].float() + w["turn_tau"] / W.DT  # turn commands land late: a lower gain does not overshoot
    rx = torch.where(tank, (err / (w["turn_fast"] * lag)).clamp(-1, 1), dx * ref.cos() - dz * ref.sin()) * mv
    ry = torch.where(tank, (err.abs() < 0.5).float(), dx * ref.sin() + dz * ref.cos()) * mv
    c, s = w["stick_rot"].cos(), w["stick_rot"].sin()
    sx, sy = (rx * c + ry * s) * w["mirror"], -rx * s + ry * c
    pad = torch.zeros(env.n, 1 + env.nb, dtype=torch.long, device=env.dev)
    pad[:, 0] = ((env.stick[None] - torch.stack([sx, sy], -1)[:, None]) ** 2).sum(-1).argmin(1)
    ar = torch.arange(env.n, device=env.dev)
    turn = fp & ~tank & mv & (err.abs() > (w["turn_fast"] * lag).clamp(min=0.35))
    for f, m in [(W.CAM_R, turn & (err > 0)), (W.CAM_L, turn & (err < 0))] + [(f, torch.ones_like(mv)) for f in fns]:
        pad[ar[m], 1 + w["btn_fn"][m, f]] = 1
    return pad


def press(env, buttons, pad=None):
    # a pad (neutral stick unless given) with raw buttons (B,) pressed where buttons >= 0
    p = torch.zeros(env.n, 1 + env.nb, dtype=torch.long, device=env.dev) if pad is None else pad.clone()
    if pad is None:
        p[:, 0] = STICK["center"]
    ok = buttons >= 0
    p[torch.arange(env.n, device=env.dev)[ok], 1 + buttons[ok]] = 1
    return p
