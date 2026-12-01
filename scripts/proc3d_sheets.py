import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from couch.sim import proc3d as P
from couch.sim import proc3d_world as W

FONT = ImageFont.load_default(size=13)


def wrap(a):
    return torch.atan2(a.sin(), a.cos())


def drive(env, t, goal, fns=()):
    # evaluation-only controller: reads telem, including the secret bindings, and steers toward goal (B,2) in world xz
    w, pos, yaw = t["world"], t["pos"], t["yaw"]
    dxz = goal - pos[:, [0, 2]]
    dist = dxz.norm(dim=-1)
    mv = (dist > 0.15) & torch.isfinite(dist)
    dx, dz = torch.nan_to_num(dxz[:, 0] / dist), torch.nan_to_num(dxz[:, 1] / dist)
    tank, fp = w["ctrl_mode"] == 1, w["cam_kind"] == 0
    ref = torch.where(tank | fp, yaw, t["cam_yaw"])
    err = wrap(torch.atan2(dx, dz) - yaw)
    rx = torch.where(tank, (err / w["turn_fast"]).clamp(-1, 1), dx * ref.cos() - dz * ref.sin()) * mv
    ry = torch.where(tank, (err.abs() < 0.5).float(), dx * ref.sin() + dz * ref.cos()) * mv
    c, s = w["stick_rot"].cos(), w["stick_rot"].sin()
    sx, sy = (rx * c + ry * s) * w["mirror"], -rx * s + ry * c
    pad = torch.zeros(env.n, 1 + env.nb, dtype=torch.long, device=env.dev)
    pad[:, 0] = ((env.stick[None] - torch.stack([sx, sy], -1)[:, None]) ** 2).sum(-1).argmin(1)
    ar = torch.arange(env.n, device=env.dev)
    turn = fp & ~tank & mv & (err.abs() > 0.3)
    for f, m in [(P.CAM_R, turn & (err > 0)), (P.CAM_L, turn & (err < 0))] + [(f, torch.ones_like(mv)) for f in fns]:
        pad[ar[m], 1 + w["btn_fn"][m, f]] = 1
    return pad


def tile(img, text, scale=2):
    im = Image.fromarray(img).resize((img.shape[1] * scale, img.shape[0] * scale), Image.NEAREST)
    out = Image.new("RGB", (im.width, im.height + 16), (20, 20, 20))
    out.paste(im, (0, 16))
    ImageDraw.Draw(out).text((3, 1), text, fill=(235, 235, 235), font=FONT)
    return out


def grid(tiles, cols, label_w=0, labels=()):
    w, h = tiles[0].width, tiles[0].height
    rows = math.ceil(len(tiles) / cols)
    out = Image.new("RGB", (label_w + cols * w, rows * h), (10, 10, 10))
    for i, t in enumerate(tiles):
        out.paste(t, (label_w + (i % cols) * w, (i // cols) * h))
    d = ImageDraw.Draw(out)
    for r, lab in enumerate(labels):
        d.multiline_text((4, r * h + 22), lab, fill=(240, 240, 200), font=FONT, spacing=3)
    return out


def gallery(out, dev):
    env = P.Proc3DEnv(n_envs=32, hw=(112, 112), device=dev, seed=2026)
    fr, _ = env.reset()
    w = env.telem()["world"]
    tiles = [tile(fr[i].cpu().numpy(), f"{W.CAMS[w['cam_kind'][i]]} | {W.BANDS[w['band'][i, 0]][:10]}/{W.BANDS[w['band'][i, 1]][:10]}") for i in range(32)]
    grid(tiles, 8).save(out / "gallery.jpg", quality=92)


def episodes(out, dev):
    env = P.Proc3DEnv(n_envs=4, hw=(112, 112), device=dev, seed=77, episode_len=720)
    fr, _ = env.reset()
    g = torch.Generator(device=dev).manual_seed(3)
    keep, hold = {0: fr.cpu().numpy()}, 0
    tl = env.telem()
    for k in range(1, 720):
        if hold <= 0:
            pad = torch.cat([torch.randint(0, 41, (4, 1), generator=g, device=dev), (torch.rand(4, env.nb, generator=g, device=dev) < 0.2).long()], 1)
            pad[torch.arange(4), 1 + env.btn_fn[:, P.PAUSE]] = 0
            hold = int(torch.randint(5, 20, (1,), generator=g, device=dev))
        hold -= 1
        fr, first = env.step(pad)
        if k % 60 == 0:
            keep[k] = fr.cpu().numpy()
    ks = sorted(keep)[:12]
    tiles = [tile(keep[k][i], f"t={k}") for i in range(4) for k in ks]
    labs = [f"ep {i}\n{W.CAMS[tl['world']['cam_kind'][i]]}\n{'tank' if tl['world']['ctrl_mode'][i] else 'cam-rel'}" for i in range(4)]
    grid(tiles, 12, 70, labs).save(out / "episodes.jpg", quality=90)


def pick(world, cond):
    idx = torch.nonzero(cond).squeeze(1)
    return idx[0].item() if len(idx) else None


def mechanics(out, dev):
    env = P.Proc3DEnv(n_envs=96, hw=(112, 112), device=dev, seed=4242, episode_len=10_000)
    env.reset()
    t = env.telem()
    w = t["world"]
    lo, hi = w["box_lo"], w["box_hi"]
    band, follow, beyond = w["band"][:, 0], w["cam_kind"] == 1, w["beyond"][:, 0]
    third = w["cam_kind"] > 0
    used = set()

    close = third & (w["cam_dist"] < 3.6) & (w["cam_h"] < 1.4) & (w["focal"] > 1.0)

    orbit = w["cam_kind"] == 2

    def choose(cond, side_view=False):
        cond = cond.clone()
        for u in used:
            cond[u] = False
        prefs = ((close & orbit, orbit) if side_view else ()) + (close, third, torch.ones_like(third))
        i = next(pick(None, cond & c) for c in prefs if (cond & c).any())
        used.add(i)
        return i

    def put(i, x, z, yaw, side=0.0):
        p = torch.tensor([x, 0.0, z], device=dev)
        env.pos[i], env.safe_pos[i], env.vel[i] = p, p, 0.0
        env.yaw[i], env.cam_yaw[i], env.grounded[i], env.sup[i] = yaw, yaw + side, True, 0
        env.ent_on[i] = False
        env.can[i], env.fn_on[i], env.latency[i], env.lives[i], env.lives_left[i] = True, True, 0, 0, 0  # staging: full body, no lag

    demos = {}
    px0, px1 = w["pit_lo"][:, 0, 0], w["pit_hi"][:, 0, 0]
    zb = (lo[:, W.BRIDGE, 2] + hi[:, W.BRIDGE, 2]) / 2
    qx0, qx1, qh = lo[:, W.PLAT, 0], hi[:, W.PLAT, 0], hi[:, W.PLAT, 1]
    D = w["depth"]
    i = choose(band == W.CHASM)
    zz = (zb[i] + 2.5 if zb[i] + 2.5 < D[i] - 1 else zb[i] - 2.5).item()
    put(i, px0[i].item() - 1.2, zz, math.pi / 2)
    demos["pit fall -> hurt flash -> fade -> respawn"] = (i, [("go", (px1[i].item() + 2, zz), 7), ("idle", None, 18)])
    i = choose((band == W.LEDGE) & ~beyond & (hi[:, W.PLAT, 1] > w["step_h"] + 0.1))
    zr = ((lo[i, W.PLAT, 2] + hi[i, W.PLAT, 2]) / 2).item()
    put(i, qx0[i].item() - 2.2, zr, math.pi / 2)
    demos["ledge: blocked, jump up"] = (i, [("go", (qx0[i].item() + 1.2, zr), 6), ("jump", (qx0[i].item() + 1.2, zr), 3), ("go", (qx0[i].item() + 1.2, zr), 6)])
    i = choose(band == W.CHASM)
    put(i, px0[i].item() - 1.5, zb[i].item(), math.pi / 2)
    demos["narrow bridge over hazard"] = (i, [("go", (px1[i].item() + 2.0, zb[i].item()), 22)])
    i = choose((band == W.SLOPE) & ~beyond)
    rz = ((w["wed_lo"][i, 0, 2] + w["wed_hi"][i, 0, 2]) / 2).item()
    put(i, w["wed_lo"][i, 0, 0].item() - 1.0, rz, math.pi / 2)
    demos["slope under the traction limit climbed"] = (i, [("go", (qx0[i].item() + 1.0, rz), 28)])
    i = choose(w["gate_door"] == 1)
    dzc = ((hi[i, 4, 2] + lo[i, 5, 2]) / 2).item()
    put(i, lo[i, 4, 0].item() - 2.5, dzc, math.pi / 2)
    demos["doorway / corridor passage"] = (i, [("go", (hi[i, 4, 0].item() + 2.5, dzc), 20)])
    i = choose(torch.ones_like(follow), side_view=True)
    cc = (lo[i, W.CRATE] + hi[i, W.CRATE]) / 2
    put(i, cc[0].item() - 1.6, cc[2].item(), math.pi / 2, side=1.0)
    demos["push crate"] = (i, [("go", (cc[0].item() + 6, cc[2].item()), 20)])
    i = choose(torch.ones_like(follow), side_view=True)
    cx, cz = (w["room_x1"][i, 0] / 2).item(), (D[i] / 2).item()
    env.ball_pos[i, 0], env.ball_on[i, 0] = torch.tensor([cx - 0.6, w["ball_r"][i, 0].item(), cz], device=dev), True
    put(i, cx - 1.5, cz, math.pi / 2, side=1.1)
    demos["grab ball, carry, throw on an arc (ball staged mid-room)"] = (i, [("idle", None, 1), ("interact", None, 1), ("go", (cx + 0.6, cz), 4),
                                                                              ("interact", None, 1), ("idle", None, 10)])
    sg = ((lo[:, W.SWITCH] + hi[:, W.SWITCH]) / 2 - (lo[:, W.GATE] + hi[:, W.GATE]) / 2)[:, [0, 2]].norm(dim=-1)
    i = choose((w["gate_door"] == 0) & (sg <= sg[w["gate_door"] == 0].quantile(0.25)))
    sc = (lo[i, W.SWITCH] + hi[i, W.SWITCH]) / 2
    gc = (lo[i, W.GATE] + hi[i, W.GATE]) / 2
    dv = (gc - sc)[[0, 2]]
    dv = dv / dv.norm()
    st = sc[[0, 2]] - dv * 1.6
    put(i, st[0].item(), st[1].item(), math.atan2(dv[0].item(), dv[1].item()))
    demos["step on switch -> distant gate opens"] = (i, [("go", (sc[0].item(), sc[2].item()), 6), ("idle", None, 16)])
    wide = (w["ent_home_hi"][:, :, 0] - w["ent_home_lo"][:, :, 0]) > 1.5
    i = choose(w["ent_on"][:, 0] & wide[:, 0], side_view=True)
    elo, ehi = w["ent_home_lo"][i, 0], w["ent_home_hi"][i, 0]
    ex, ez = ((elo[0] + ehi[0]) / 2).item(), ((elo[1] + ehi[1]) / 2).item()
    put(i, ex, ez - 2.4, 0.0, side=1.2)
    env.ent_on[i, 0], env.ent_pos[i, 0], env.ent_yaw[i, 0], env.ent_state[i, 0] = True, torch.tensor([ex, 0.0, ez], device=dev), math.pi, P.PATROL
    env.ent_range[i, 0] = 4.0
    demos["entity: patrol, wind-up telegraph, lunge, hit flash + knockback"] = (i, [("idle", None, 24)])
    i = choose(w["ent_on"][:, 1], side_view=True)
    elo, ehi = w["ent_home_lo"][i, 1], w["ent_home_hi"][i, 1]
    ex, ez = ((elo[0] + ehi[0]) / 2).item(), ((elo[1] + ehi[1]) / 2).item()
    lat = -min(1.4, ((ehi[0] - elo[0]) / 2).item() + 0.4)
    put(i, ex + lat, ez + 0.3, math.pi, side=0.9)
    env.ent_on[i, 1], env.ent_pos[i, 1], env.ent_yaw[i, 1], env.ent_state[i, 1] = True, torch.tensor([ex, 0.0, ez], device=dev), 0.0, P.PATROL
    env.ent_sight[i, 1], env.ent_v[i, 1] = 0.0, 0.0
    env.ent_wp[i, 1] = torch.tensor([ex, ez + 50.0], device=dev)
    demos["flank: circle behind, interact -> disabled"] = (i, [("go", (ex + lat, ez - 1.7), 5), ("go", (ex, ez - 1.7), 4), ("go", (ex, ez - 1.0), 3),
                                                               ("interact", None, 1), ("idle", None, 6)])
    i = choose(torch.ones_like(follow))
    ahead = (t["pos"][i, 0] + 3 * t["yaw"][i].sin()).item(), (t["pos"][i, 2] + 3 * t["yaw"][i].cos()).item()
    demos["pause button: dim + overlay, world frozen, unpause"] = (i, [("go", ahead, 2), ("pause", ahead, 1), ("go", ahead, 4), ("pause", ahead, 1), ("go", ahead, 4)])
    i = choose(w["col_on"][:, 0] & (w["cam_kind"] == 0) & ~w["indoor"])
    cp = w["col_pos"][i, 0]
    put(i, cp[0].item() - 2.4, cp[2].item(), math.pi / 2)
    demos["collectible vanishes, HUD pip ticks"] = (i, [("go", (cp[0].item() + 2, cp[2].item()), 12)])

    plans = {i: [s for s in plan for _ in range(s[2])] for i, plan in demos.values()}
    T = max(len(p) for p in plans.values())
    frames, tels = [], []
    fr = env._frames()
    frames.append(fr.cpu().numpy())
    tels.append(env.telem())
    for k in range(T):
        t = tels[-1]
        goal = torch.full((env.n, 2), float("nan"), device=dev)
        fns = {f: torch.zeros(env.n, dtype=torch.bool, device=dev) for f in (P.JUMP, P.INTERACT, P.PAUSE)}
        for i, plan in plans.items():
            if k >= len(plan):
                continue
            kind, tgt = plan[k][0], plan[k][1]
            if kind == "put":
                put(i, tgt[0], tgt[1], math.pi / 2)
            if kind in ("go", "jump", "interact", "pause") and tgt is not None:
                goal[i] = torch.tensor(tgt, device=dev)
            if kind == "jump":
                fns[P.JUMP][i] = True
            if kind == "interact":
                fns[P.INTERACT][i] = True
            if kind == "pause":
                fns[P.PAUSE][i] = True
        if any(plan[min(k, len(plan) - 1)][0] == "put" for plan in plans.values()):
            t = env.telem()
        pad = drive(env, t, goal)
        ar = torch.arange(env.n, device=dev)
        for f, m in fns.items():
            pad[ar[m], 1 + env.btn_fn[m, f]] = 1
        fr, _ = env.step(pad)
        frames.append(fr.cpu().numpy())
        tels.append(env.telem())

    rows, labels, report = [], [], {}
    for name, (i, plan) in demos.items():
        n = len(plans[i])
        ks = [int(round(v)) for v in np.linspace(0, n, 6)]
        if name.startswith("pit"):
            ys = [tl["pos"][i, 1].item() for tl in tels[:n + 1]]
            fall = next((k for k in range(n + 1) if tels[k]["events"]["fall"][i]), 6)
            resp = next((k for k in range(n + 1) if tels[k]["events"]["respawn"][i]), fall + 5)
            ks = [0, max(1, next((k for k, y in enumerate(ys) if y < -0.3), 3)), fall, fall + 2, resp, min(n, resp + 4)]
        if name.startswith("entity"):
            sts = [tl["ent_state"][i, 0].item() for tl in tels[:n + 1]]
            wnd = [k for k, s in enumerate(sts) if s == P.WIND]
            hurt = next((k for k in range(n + 1) if tels[k]["events"]["hurt"][i]), None)
            if wnd and hurt is not None:
                lk = next((k for k in range(wnd[0], n + 1) if sts[k] == P.LUNGE), hurt)
                ks = [max(0, wnd[0] - 1), wnd[0] + 1, lk - 1, lk, hurt, min(n, hurt + 3)]
        if name.startswith("grab"):
            gk = next((k for k in range(n + 1) if tels[k]["events"]["grab"][i]), 2)
            tk = next((k for k in range(n + 1) if tels[k]["events"]["throw"][i]), gk + 7)
            ks = [0, gk, gk + 4, tk, tk + 2, min(n, tk + 7)]
        if name.startswith("collectible"):
            pk = next((k for k in range(n + 1) if tels[k]["events"]["pickup"][i]), 5)
            ks = [0, max(0, pk - 3), max(0, pk - 1), pk, pk + 1, min(n, pk + 4)]
        if name.startswith("pause"):
            ks = [0, 1, 2, 5, 7, 11]
        tiles = []
        for k in ks:
            k = min(k, T)
            tl = tels[k]
            ev = [e for e, v in tl["events"].items() if v[i]]
            st = ""
            if name.startswith("entity") or name.startswith("flank"):
                st = " " + ["patrol", "WINDUP", "LUNGE", "recover", "disabled"][tl["ent_state"][i, 0 if name.startswith("entity") else 1].item()]
            if name.startswith("slope") or name.startswith("ledge"):
                st = f" y={tl['pos'][i, 1].item():.2f}"
            tiles.append(tile(frames[k][i], f"t={k} hp={tl['health'][i].item():.2f}{st} {' '.join(ev)}"[:40]))
        rows += tiles
        labels.append(name.replace(", ", ",\n").replace(" -> ", " ->\n") + f"\n[{W.CAMS[w['cam_kind'][i]]}]")
        report[name] = dict(world=i, cam=W.CAMS[w["cam_kind"][i]], ctrl="tank" if w["ctrl_mode"][i] else "cam-rel",
                            events={e: int(sum(bool(tl["events"][e][i]) for tl in tels)) for e in P.EVENTS})
    grid(rows, 6, 190, labels).save(out / "mechanics.jpg", quality=90)
    return report


def limits(out, dev):
    # one strip per obstacle at 0.6, 1.0 and 1.4 of this body's limit (gap: walking jump reach, ledge: jump height, slope:
    # traction), then a crib run of 48-tick worlds; evaluation-only staging places each body before its obstacle
    rows, labels, report = [], [], {}
    specs = [("gap", 0.1, lambda f: f / 1.6, "reach"), ("ledge", 0.5, lambda f: f / 1.8, "jump height"), ("slope", 0.7, lambda f: (f - 0.3) / 1.5, "traction")]
    fr_ = (0.6, 1.0, 1.4)
    p = torch.full((9, len(W.NAMES)), 0.5, device=dev)
    for k, v in dict(can_turn=1, can_walk=1, can_jump=1, can_interact=1, can_dash=0, can_strafe=1, latency=0, tank=0, cam=0.6, detour=0,
                     entities=0, balls=0, lives=0, jump_hold=0, indoor=0, bright=0.65, fog=0.2, cam_dist=0.9, cam_height=0.6, fov=0.5).items():
        p[:, W.IDX[k]] = v
    for a_, (name, bp, conv, unit) in enumerate(specs):
        for b_, f in enumerate(fr_):
            p[3 * a_ + b_, W.IDX["band1"]], p[3 * a_ + b_, W.IDX[name]] = bp, conv(f)
    env = P.Proc3DEnv(n_envs=9, hw=(112, 112), device=dev, seed=7, sampler=p, episode_len=100_000)
    env.reset()
    t = env.telem()
    w = t["world"]
    lo, hi = w["box_lo"], w["box_hi"]
    start = torch.where(w["pit_on"][:, 0], w["pit_lo"][:, 0, 0], torch.where(w["wed_on"][:, 0], w["wed_lo"][:, 0, 0], lo[:, W.PLAT, 0]))
    end = torch.where(w["pit_on"][:, 0], w["pit_hi"][:, 0, 0], hi[:, W.PLAT, 0])
    zc = torch.where(w["pit_on"][:, 0], (w["pit_lo"][:, 0, 1] + w["pit_hi"][:, 0, 1]) / 2, (lo[:, W.PLAT, 2] + hi[:, W.PLAT, 2]) / 2)
    for i in range(9):
        q = torch.tensor([max(start[i].item() - 2.5, w["room_x0"][i, 1].item() + 0.45), 0.0, zc[i].item()], device=dev)
        env.pos[i], env.safe_pos[i], env.vel[i] = q, q, 0.0
        env.yaw[i], env.cam_yaw[i], env.grounded[i] = math.pi / 2, math.pi / 2 - 0.9, True
    goal = torch.stack([end + 3.0, zc], -1)
    take = torch.where(w["pit_on"][:, 0], start - 0.1, start - 0.6)
    frames, tels, jumped = [env._frames().cpu().numpy()], [env.telem()], torch.zeros(9, dtype=torch.long, device=dev)
    for k in range(30):
        tl = tels[-1]
        pad = drive(env, tl, goal)
        go = ((tl["pos"][:, 0] + tl["vel"][:, 0] * P.DT > take) | (jumped > 0)) & (jumped < 8) & (torch.arange(9, device=dev) < 6)  # next tick passes the take-off
        jumped = jumped + go.long()
        ar = torch.arange(9, device=dev)
        pad[ar[go], 1 + env.btn_fn[go, P.JUMP]] = 1
        fr, _ = env.step(pad)
        frames.append(fr.cpu().numpy())
        tels.append(env.telem())
    for a_, (name, bp, conv, unit) in enumerate(specs):
        for b_, f in enumerate(fr_):
            i = 3 * a_ + b_
            fell = any(bool(tl["events"]["fall"][i]) for tl in tels)
            ymax = max(tl["pos"][i, 1].item() for tl in tels)
            past = tels[-1]["pos"][i, 0].item() > end[i].item()
            out_ = "fell in" if fell else ("crossed" if past else "blocked")
            lim = w["beyond"][i, 0].item()
            report[f"{name} {f}"] = dict(outcome=out_, beyond_limit=lim, detour_lane=bool(w["lane"][i, 0]), y_max=round(ymax, 2))
            rows += [tile(frames[k][i], f"t={k} y={tels[k]['pos'][i, 1].item():.2f}" + (" fall" if tels[k]["events"]["fall"][i] else "")) for k in (0, 6, 10, 14, 20, 30)]
            labels.append(f"{name} {f} x {unit}\n{'past the limit' if lim else 'within limit'}\n{out_}" + ("\n(lane beside)" if w["lane"][i, 0] else ""))
    crib = P.Proc3DEnv(n_envs=1, hw=(112, 112), device=dev, seed=11, episode_len=48)
    fr, _ = crib.reset()
    g = torch.Generator(device=dev).manual_seed(1)
    keep = [(0, fr[0].cpu().numpy(), crib.telem())]
    for k in range(1, 145):
        pad = torch.cat([torch.randint(0, 41, (1, 1), generator=g, device=dev), (torch.rand(1, crib.nb, generator=g, device=dev) < 0.15).long()], 1)
        pad[0, 1 + crib.btn_fn[0, P.PAUSE]] = 0
        fr, first = crib.step(pad)
        if k % 24 == 0 or bool(first[0]):
            keep.append((k, fr[0].cpu().numpy(), crib.telem()))
    keep = keep[:6]
    rows += [tile(im, f"t={k} {W.CAMS[tl['world']['cam_kind'][0]]} {'tank' if tl['world']['ctrl_mode'][0] else 'rel'}") for k, im, tl in keep]
    labels.append("crib: 48-tick worlds\n(new world, camera\nand controller each)")
    report["crib"] = [dict(t=k, seed=int(tl["seed"][0]), cam=W.CAMS[tl["world"]["cam_kind"][0]]) for k, im, tl in keep]
    grid(rows, 6, 190, labels).save(out / "limits.jpg", quality=90)
    return report


def bench(dev):
    res = {}
    for name, B, ep in (("B64", 64, None), ("B256", 256, None), ("B512", 512, None), ("B64_crib48", 64, 48)):
        env = P.Proc3DEnv(n_envs=B, hw=(112, 112), device=dev, seed=9, episode_len=ep)
        env.reset()
        env.ep_t = (torch.rand(B, generator=torch.Generator(device=dev).manual_seed(B), device=dev) * env.ep_len).long()  # steady-state reset rate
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
        res[name] = dict(steps_per_s=round(n * B / dt), ms_per_batch_step=round(1000 * dt / n, 2), episodes_reset_while_timed=int(resets))
        del env
        torch.cuda.empty_cache()
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/yezus/agent/runs/lab/S1-proc3d-v2/20261201")
    ap.add_argument("--only", default="gallery,episodes,mechanics,limits,bench")
    a = ap.parse_args()
    out, dev = Path(a.out), "cuda"
    out.mkdir(parents=True, exist_ok=True)
    todo = a.only.split(",")
    if "gallery" in todo:
        gallery(out, dev)
    if "episodes" in todo:
        episodes(out, dev)
    if "mechanics" in todo:
        print(json.dumps(mechanics(out, dev), indent=1))
    if "limits" in todo:
        res = limits(out, dev)
        print(json.dumps(res, indent=1))
        (out / "limits.json").write_text(json.dumps(res, indent=1))
    if "bench" in todo:
        res = dict(gpu=torch.cuda.get_device_name(0), cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), hw=[112, 112],
                   torch=torch.__version__, measured=time.strftime("%Y-%m-%d %H:%M"), load_avg=os.getloadavg(),
                   what="env.step(pad) = physics + render + HUD + auto-reset, eager PyTorch, chunk=64; worlds from the default sampler (uniform "
                        "params); clocks staggered so episodes end at the steady-state rate; 20 warm-up then 100 timed steps; random pads "
                        "(each button p=0.2); world-steps/s = B * steps / wall time; nothing else of this session ran on this GPU",
                   **bench(dev))
        print(json.dumps(res, indent=1))
        (out / "bench.json").write_text(json.dumps(res, indent=1))
