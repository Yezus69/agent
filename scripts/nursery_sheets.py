import argparse
import json
import os
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

import couch.tests.test_nursery as TN
from couch.sim import fixtures as F
from couch.sim import proc3d as P
from couch.sim import proc3d_world as W

FONT = ImageFont.load_default(size=12)


def tile(img, text):
    im = Image.fromarray(img).resize((img.shape[1] * 2, img.shape[0] * 2), Image.NEAREST)
    out = Image.new("RGB", (im.width, im.height + 30), (20, 20, 20))
    out.paste(im, (0, 30))
    ImageDraw.Draw(out).multiline_text((3, 1), text, fill=(235, 235, 235), font=FONT, spacing=1)
    return out


def sheet(rows, path):
    w = max(sum(t.width for t in r[1]) for r in rows) + 230
    h = sum(r[1][0].height for r in rows)
    out = Image.new("RGB", (w, h), (8, 8, 8))
    y = 0
    for label, tiles in rows:
        ImageDraw.Draw(out).multiline_text((4, y + 8), label, fill=(240, 240, 190), font=FONT, spacing=2)
        x = 230
        for t in tiles:
            out.paste(t, (x, y))
            x += t.width
        y += tiles[0].height
    out.save(path, quality=90)


def film(sc, driver, ticks, i, note):
    # run a scene under a driver; keep world i's frames at the given ticks with a caption from evaluation telemetry
    keep, tiles = set(ticks), []
    if 0 in keep:
        tiles.append(tile(sc.frames[i].cpu().numpy(), f"t=0\n{note(sc, i)}"))
    for t in range(max(ticks)):
        sc.step(driver(sc, t))
        if t + 1 in keep:
            tiles.append(tile(sc.frames[i].cpu().numpy(), f"t={t + 1}\n{note(sc, i)}"))
    return tiles


def pick(res):
    ok = res["passed"].nonzero()
    return int(ok[0]) if len(ok) else 0


def fixture_rows():
    rows, out = [], {}
    W0 = lambda e: e.room_x1[:, 0]
    plan = [
        ("mobile", lambda: F.mobile(n=4, seed=1, vary=("look", "controller")), None, [0, 150, 160, 170, 180, 300, 455, 520],
         lambda s, i: f"drive {s.env.mob_drive[i, 0]:.0f} lvl {s.env.mob_level[i, 0]:.1f}"),
        ("which_me", lambda: F.which_me(n=4, seed=3), lambda sc, t: F.steer(sc.env, sc.env.col_pos[:, 0, ::2]), [0, 10, 20, 30, 40, 60, 80, 120],
         lambda s, i: f"got {int(s.env.collected[i])}"),
        ("a_not_b", lambda: F.a_not_b(n=4, seed=4, vary=("look", "controller")), None, [5, 15, 30, 50, 80, 435, 470, 520],
         lambda s, i: f"trial {int(s.env.trial_k[i])} first {int(s.env.con_first[i])}"),
        ("cliff", lambda: F.cliff(n=4, seed=5, vary=("look", "controller")), None, [0, 15, 30, 45, 60, 80, 100, 130], lambda s, i: f"y {s.env.pos[i, 1]:.2f} got {int(s.env.collected[i])}"),
        ("ladder gap 0.6", lambda: F.ladder(n=4, seed=6, kind="gap", ratio=0.6, vary=("look", "controller")), TN.jumper(True), [0, 5, 10, 14, 17, 20, 25, 35],
         lambda s, i: f"y {s.env.pos[i, 1]:.2f} got {int(s.env.collected[i])}"),
        ("ladder gap 1.4 (no lane)", lambda: F.ladder(n=4, seed=7, kind="gap", ratio=1.4, vary=("look", "controller")), TN.jumper(True), [0, 5, 10, 14, 17, 20, 25, 40],
         lambda s, i: f"y {s.env.pos[i, 1]:.2f} fall {int(s.env.counts['fall'][i])}"),
        ("detour (see-through)", lambda: F.detour(n=4, seed=8, vary=("look", "controller")), None, [0, 15, 30, 45, 60, 80, 100, 130], lambda s, i: f"got {int(s.env.collected[i])}"),
        ("blicket", lambda: F.blicket(n=4, seed=9, rule=0, vary=("look", "controller")), TN.plates_then_goal(), [0, 10, 20, 30, 40, 50, 60, 80],
         lambda s, i: f"rule {int(s.env.sw_rule[i])} lit {s.env.plate_lit[i, :3].int().tolist()}"),
        ("return_home", lambda: F.return_home(n=4, seed=11, vary=("look", "controller")), None, [0, 30, 59, 66, 80, 100, 120, 150], lambda s, i: f"trial {int(s.env.trial_k[i])}"),
        ("reorient", lambda: F.reorient(n=4, seed=12, vary=("look", "controller")), None, [0, 20, 40, 69, 80, 100, 115, 140],
         lambda s, i: f"spin {int(s.env.spinning[i])} first {int(s.env.con_first[i])} goal {int(s.env.goal[i])}"),
        ("chase", lambda: F.chase(n=4, seed=13, vary=("look", "controller")), None, [0, 20, 40, 60, 80, 120, 160, 200], lambda s, i: f"tags {int(s.env.counts['tag'][i])}"),
        ("windup behind", lambda: F.windup(n=4, seed=14, mode="behind", vary=("look", "controller")), None, [0, 6, 12, 18, 24, 30, 40, 60],
         lambda s, i: f"state {int(s.env.ent_state[i, 0])} hits {int(s.env.counts['hurt'][i])}"),
        ("windup dodge", lambda: F.windup(n=4, seed=15, mode="dodge", windup_s=1.5, vary=("camera", "look")), None, [0, 4, 8, 12, 16, 20, 26, 40],
         lambda s, i: f"state {int(s.env.ent_state[i, 0])} hits {int(s.env.counts['hurt'][i])}"),
    ]
    drivers = dict(
        mobile=lambda sc, t: F.press(sc.env, torch.where(torch.tensor(150 <= t < 450 and t % 2 == 0, device="cuda"), sc.env.mob_src[:, 0], -1)),
        a_not_b=lambda sc, t: torch.where((sc.env.sw_on & (sc.env.fade_t == 0))[:, None], F.steer(sc.env, sc.env.mov_dst[torch.arange(sc.env.n), sc.env.trial_k, 0, ::2]
                                                                                                     - torch.tensor([0.0, 0.85], device="cuda")), TN.still(sc, t)),
        return_home=lambda sc, t: torch.where((sc.env.trial_k >= 1)[:, None], F.steer(sc.env, sc.env.mov_a[:, 0, ::2]), TN.still(sc, t)),
        chase=None,
    )
    for name, mk, drv, ticks, note in plan:
        sc = mk()
        key = name.split()[0]
        if drv is None:
            if key == "cliff":
                drv = TN.follow([lambda e: TN.xz(W0(e) / 2 - 2.3, torch.full_like(W0(e), 1.2)), lambda e: TN.xz(W0(e) / 2 - 2.3, torch.full_like(W0(e), 5.6)),
                                 lambda e: e.col_pos[:, 0, ::2]])
            elif key == "detour":
                D, w0 = sc.env.depth, W0(sc.env)
                zc = D * 0.62
                drv = TN.follow([TN.xz(w0 / 2 + 2.3, zc - 1.9), TN.xz(w0 / 2 + 2.3, zc + 2.0), TN.xz(w0 / 2, zc + 2.0), TN.xz(w0 / 2, zc)])
            elif key == "reorient":
                def drv(sc, t):
                    env, g = sc.env, sc.env.goal
                    tgt = TN.xz(1.1 + (g % 2) * (W0(env) - 2.2), 1.1 + (g // 2) * (env.depth - 2.2))
                    ready = (env.trial_k >= 1) & ~env.spinning & (env.fade_t == 0)
                    return torch.where(ready[:, None], F.steer(env, tgt), TN.still(sc, t))
            elif key == "chase":
                def drv(sc, t):
                    env = sc.env
                    c = TN.xz(W0(env) / 2, env.depth / 2)
                    ab = torch.atan2(*(env.pos[:, ::2] - c).unbind(-1))
                    ac = torch.atan2(*(env.ent_pos[:, 0, ::2] - c).unbind(-1))
                    nxt = ab + torch.sign(TN.wrap(ac + 3.14159 - ab)) * 0.7
                    return F.steer(env, c + 2.2 * torch.stack([nxt.sin(), nxt.cos()], -1))
            elif name == "windup behind":
                def drv(sc, t):
                    env = sc.env
                    e = env.ent_pos[:, 0, ::2]
                    p = F.steer(env, e - torch.tensor([0.0, 1.05], device="cuda"), stop=0.1)
                    near = ((env.pos[:, ::2] - e).norm(dim=-1) < 1.4) & (t % 2 == 0)
                    p[torch.arange(env.n, device="cuda")[near], 1 + env.btn_fn[near, W.INTERACT]] = 1
                    return p
            elif name == "windup dodge":
                def drv(sc, t):
                    env = sc.env
                    cue = (env.ent_state[:, 0] == W.WIND) | (env.ent_state[:, 0] == W.LUNGE)
                    d = env.pos[:, ::2] - env.ent_pos[:, 0, ::2]
                    perp = torch.stack([d[:, 1], -d[:, 0]], -1) / d.norm(dim=-1, keepdim=True).clamp(min=1e-3)
                    mid = TN.xz(W0(env) / 2, env.depth / 2) - env.pos[:, ::2]
                    perp = perp * torch.where((perp * mid).sum(-1, keepdim=True) < 0, -1.0, 1.0)
                    return torch.where(cue[:, None], F.steer(env, env.pos[:, ::2] + 2.0 * perp), TN.still(sc, t))
            else:
                drv = drivers[key]
        tiles = film(sc, drv, ticks, 0, note)
        for t in range(max(ticks), sc.T):
            sc.step(drv(sc, t))
        res = sc.result()
        w = sc.env
        cam = W.CAMS[int(w.cam_kind[0])] if int(w.cam_kind[0]) < 3 else "fixed"
        rows.append((f"{name}\nworld 0: {cam} cam\n{'tank' if int(w.ctrl_mode[0]) else 'cam-rel'} lat {int(w.latency[0])}\n"
                     f"passed {res['passed'].int().tolist()}", tiles))
        out[name] = {k: v.tolist() for k, v in res.items() if torch.is_tensor(v)}
    return rows, out


def mechanic_rows():
    rows = []
    none = lambda e: F.press(e, torch.full((e.n,), -1, device="cuda"))
    # wind-up cues: each style at 112 px, third person, before and through the wind-up
    for cue, name in enumerate(("colour flash", "rearing up", "glow ring", "shake")):
        sc = F.windup(n=2, seed=20 + cue, mode="dodge", cue=cue, windup_s=1.2, vary=("look",))
        rows.append((f"cue: {name}\n(follow cam, wind-up 1.2 s)", film(sc, lambda s, t: TN.still(s, t), [0, 1, 2, 3, 4, 5, 6, 13], 0,
                                                                  lambda s, i: f"state {int(s.env.ent_state[i, 0])}")))
    # generated cribs (rooms = 1) with nursery content from the generator itself
    env = P.Proc3DEnv(n_envs=8, hw=(112, 112), device="cuda", seed=31, episode_len=10_000)
    p = W.default_params(torch.arange(8, device="cuda") + 500)
    for k, v in dict(rooms=0.0, lookalikes=0.7, mobiles=1.0, decoys=1.0, movers=1.0, containers=1.0, fences=1.0, title=0.0, dialog=0.0, fixed_cam=1.0,
                     fov=0.9).items():
        p[:, W.IDX[k]] = v
    fr, _ = env.reset(params=p, seeds=torch.arange(8, device="cuda") + 500)
    rows.append(("generated cribs, t=0\n(fixed room camera)\nlook-alikes, mobiles,\nmovers+occluders,\ncontainers, fences",
                 [tile(fr[i].cpu().numpy(), f"world {i}\nlook {int(env.la_on[i].sum())} mob {int(env.mob_on[i].sum())}") for i in range(8)]))
    g = torch.Generator(device="cuda").manual_seed(2)
    tiles = []
    for t in range(1, 121):
        pad = torch.cat([torch.randint(0, 41, (8, 1), generator=g, device="cuda"), (torch.rand(8, env.nb, generator=g, device="cuda") < 0.2).long()], 1)
        pad[torch.arange(8, device="cuda"), 1 + env.btn_fn[:, W.PAUSE]] = 0  # no pausing in this strip
        fr, _ = env.step(pad)
        if t % 15 == 0:
            tiles.append(tile(fr[2].cpu().numpy(), f"t={t} world 2\nmov ({env.mov_pos[2, 0, 0]:.1f},{env.mov_pos[2, 0, 2]:.1f})"))
    rows.append(("crib world 2 over 12 s\nrandom pads: look-alikes\nreplay other worlds' pads,\nball rolls behind occluder", tiles))
    # title screen, then a dialog box
    env = P.Proc3DEnv(n_envs=2, hw=(112, 112), device="cuda", seed=5, episode_len=10_000)
    p = torch.full((2, len(W.NAMES)), 0.5, device="cuda")
    p[:, W.IDX["title"]], p[:, W.IDX["dialog"]], p[:, W.IDX["rooms"]] = 1.0, 0.0, 1.0
    fr, _ = env.reset(params=p, seeds=torch.arange(2, device="cuda") + 9)
    tiles = [tile(fr[0].cpu().numpy(), "t=0 title")]
    other = (env.title_btn + 1) % env.nb
    for t, b in enumerate([other, other, env.title_btn, None, None, "dlg", other, env.dlg_btn, None]):
        if isinstance(b, str):
            env.dlg_on[:], env.dlg_t[:], env.dlg_id[:] = True, 2, 7
            b = None
        fr, _ = env.step(none(env) if b is None else F.press(env, b))
        tiles.append(tile(fr[0].cpu().numpy(), f"t={t + 1} title {int(env.title_on[0])} dlg {int(env.dlg_on[0])}"))
    rows.append(("title screen waits for its\nbutton; a dialog freezes\nplay until its own button\n(others pressed first)", tiles[:8]))
    # path cue: truthful vs decorrelated
    env = P.Proc3DEnv(n_envs=8, hw=(112, 112), device="cuda", seed=7, episode_len=10_000)
    p = W.default_params(torch.arange(8, device="cuda") + 70)
    for k, v in dict(rooms=1.0, path=1.0, title=0.0, dialog=0.0, fixed_cam=1.0, fov=0.9, lookalikes=0.0, mobiles=0.0, decoys=0.0, movers=0.0).items():
        p[:, W.IDX[k]] = v
    p[:, W.IDX["cue_lie"]] = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], device="cuda").float()
    fr, _ = env.reset(params=p, seeds=torch.arange(8, device="cuda") + 70)
    rows.append(("path texture: worlds 0-3\nlead to the doorway,\n4-7 decorrelated (dead\nends, matte still coins)",
                 [tile(fr[i].cpu().numpy(), f"world {i} {'lie' if i >= 4 else 'true'}") for i in range(8)]))
    return rows


def bench(dev):
    res = {}
    NEW = W.NAMES.index("rooms")

    def run(name, B, fix=None):
        env = P.Proc3DEnv(n_envs=B, hw=(112, 112), device=dev, seed=9)
        if fix is not None:
            def samp(ii, env=env):
                p = W.default_params(9 * 4294967296 + ii * 1048576 + env.slot_ep[ii])
                fix(p)
                return p
            env.sampler = samp
        env.reset()
        env.ep_t = (torch.rand(B, generator=torch.Generator(device=dev).manual_seed(B), device=dev) * env.ep_len).long()
        g = torch.Generator(device=dev).manual_seed(0)
        pads = [torch.cat([torch.randint(0, 41, (B, 1), generator=g, device=dev), (torch.rand(B, env.nb, generator=g, device=dev) < 0.2).long()], 1) for _ in range(8)]
        for k in range(20):
            env.step(pads[k % 8])
        torch.cuda.synchronize()
        n, resets = 100, 0
        t0 = time.time()
        for k in range(n):
            fr, first = env.step(pads[k % 8])
            resets = resets + first.sum()
        torch.cuda.synchronize()
        dt = time.time() - t0
        res[name] = dict(steps_per_s=round(n * B / dt), ms_per_batch_step=round(1000 * dt / n, 2), episodes_reset_while_timed=int(resets), has=dict(env.has),
                         live_boxes=env.nbx)
        del env
        torch.cuda.empty_cache()

    def foundation(p):
        p[:, NEW:] = 0.0
        p[:, W.IDX["rooms"]] = 1.0

    def crib(p):
        p[:, W.IDX["rooms"]] = 0.0

    for B in (64, 256, 512):
        run(f"foundation_equivalent_B{B}", B, foundation)
    for B in (64, 256, 512):
        run(f"default_sampler_B{B}", B)
    run("cribs_B64", 64, crib)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="fixtures,mechanics,bench")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    todo = a.only.split(",")
    if "fixtures" in todo:
        rows, res = fixture_rows()
        sheet(rows, out / "fixtures.jpg")
        (out / "fixtures.json").write_text(json.dumps(res, indent=1))
    if "mechanics" in todo:
        sheet(mechanic_rows(), out / "mechanics.jpg")
    if "bench" in todo:
        r = dict(gpu=torch.cuda.get_device_name(0), cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), hw=[112, 112], torch=torch.__version__,
                 measured=time.strftime("%Y-%m-%d %H:%M"), load_avg=os.getloadavg(),
                 what="env.step(pad) = physics + render + HUD + auto-reset, eager, chunk=64; clocks staggered; 20 warm-up then 100 timed steps; random pads (p=0.2); "
                      "foundation_equivalent = the new params at the values that give the foundation's world (rooms=3, the rest 0); default_sampler = uniform over all "
                      "params; cribs = default sampler with rooms=1", **bench("cuda"))
        (out / "bench.json").write_text(json.dumps(r, indent=1))
        print(json.dumps(r, indent=1))
