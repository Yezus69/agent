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
    rx = torch.where(tank, (err / (w["turn_v"] * P.DT)).clamp(-1, 1), dx * ref.cos() - dz * ref.sin()) * mv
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
    band, follow = w["band"][:, 0], w["cam_kind"] == 1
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

    demos = {}
    px0, px1 = w["pit_lo"][:, 0, 0], w["pit_hi"][:, 0, 0]
    zb = (lo[:, W.BRIDGE, 2] + hi[:, W.BRIDGE, 2]) / 2
    qx0, qx1, qh = lo[:, W.PLAT, 0], hi[:, W.PLAT, 0], hi[:, W.PLAT, 1]
    D = w["depth"]
    i = choose(band == W.CHASM)
    zz = (zb[i] + 2.5 if zb[i] + 2.5 < D[i] - 1 else zb[i] - 2.5).item()
    put(i, px0[i].item() - 1.2, zz, math.pi / 2)
    demos["pit fall -> hurt flash -> fade -> respawn"] = (i, [("go", (px1[i].item() + 2, zz), 7), ("idle", None, 18)])
    i = choose(band == W.JUMP)
    zr = ((w["wed_lo"][i, 0, 2] + w["wed_hi"][i, 0, 2]) / 2).item()
    put(i, qx0[i].item() - 2.2, zr, math.pi / 2)
    demos["ledge: blocked, jump up"] = (i, [("go", (qx0[i].item() + 1.2, zr), 6), ("jump", (qx0[i].item() + 1.2, zr), 1), ("go", (qx0[i].item() + 1.2, zr), 8)])
    i = choose(band == W.CHASM)
    put(i, px0[i].item() - 1.5, zb[i].item(), math.pi / 2)
    demos["narrow bridge over hazard"] = (i, [("go", (px1[i].item() + 2.0, zb[i].item()), 22)])
    i = choose((band == W.HIGH) & w["wed_on"][:, 1])
    rz = ((w["wed_lo"][i, 0, 2] + w["wed_hi"][i, 0, 2]) / 2).item()
    sz = ((w["wed_lo"][i, 1, 2] + w["wed_hi"][i, 1, 2]) / 2).item()
    put(i, w["wed_lo"][i, 0, 0].item() - 1.0, rz, math.pi / 2)
    demos["ramp climbed (1-3) vs steep slope slides back (4-6)"] = (i, [("go", (qx0[i].item() + 1.0, rz), 14), ("put", (w["wed_lo"][i, 1, 0].item() - 1.0, sz), 1),
                                                                          ("go", (qx0[i].item() + 1.0, sz), 14)])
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
    env.ball_pos[i, 0] = torch.tensor([cx - 0.6, w["ball_r"][i, 0].item(), cz], device=dev)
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
        if name.startswith("ramp"):
            ks = [0, 6, 13, 16, 19, 28]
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
            if name.startswith("ramp") or name.startswith("ledge"):
                st = f" y={tl['pos'][i, 1].item():.2f}"
            tiles.append(tile(frames[k][i], f"t={k} hp={tl['health'][i].item():.2f}{st} {' '.join(ev)}"[:40]))
        rows += tiles
        labels.append(name.replace(", ", ",\n").replace(" -> ", " ->\n") + f"\n[{W.CAMS[w['cam_kind'][i]]}]")
        report[name] = dict(world=i, cam=W.CAMS[w["cam_kind"][i]], ctrl="tank" if w["ctrl_mode"][i] else "cam-rel",
                            events={e: int(sum(bool(tl["events"][e][i]) for tl in tels)) for e in P.EVENTS})
    grid(rows, 6, 190, labels).save(out / "mechanics.jpg", quality=90)
    return report


def route(w):
    lo, hi, D, B = w["box_lo"], w["box_hi"], w["depth"], w["depth"].shape[0]
    sw = (lo[:, W.SWITCH] + hi[:, W.SWITCH])[:, [0, 2]] / 2
    zero = torch.zeros_like(D)
    pts = []

    def add(x, z, jx=None):
        pts.append(torch.stack([x, z, jx if jx is not None else torch.full_like(D, 1e9)], -1))

    for j in range(2):
        zc = (hi[:, 4 + 3 * j, 2] + lo[:, 5 + 3 * j, 2]) / 2
        a = torch.stack([lo[:, 4 + 3 * j, 0] - 0.7, zc], -1)
        e = torch.stack([hi[:, 4 + 3 * j, 0] + 0.7, zc], -1)
        if j == 0:
            s = torch.where((w["gate_door"] == 0)[:, None], sw, a)
            add(s[:, 0], s[:, 1])
        add(a[:, 0], a[:, 1])
        add(e[:, 0], e[:, 1])
        if j == 0:
            s = torch.where((w["gate_door"] == 1)[:, None], sw, e)
            add(s[:, 0], s[:, 1])
        b = w["band"][:, j]
        px0, px1 = w["pit_lo"][:, j, 0], w["pit_hi"][:, j, 0]
        qx0, qx1 = lo[:, W.PLAT + j, 0], hi[:, W.PLAT + j, 0]
        zr = (w["wed_lo"][:, 2 * j, 2] + w["wed_hi"][:, 2 * j, 2]) / 2
        zb = (lo[:, W.BRIDGE + j, 2] + hi[:, W.BRIDGE + j, 2]) / 2
        rx0, rs = w["wed_lo"][:, 2 * j, 0], w["room_x0"][:, j + 1] + 0.5
        x1 = torch.where(b == W.CHASM, px0 - 1.4, torch.where(b == W.GAP, px0 - 1.8, torch.where(b == W.HIGH, rx0 - 0.8, qx0 - 1.6))).clamp(min=rs)
        x2 = torch.where(b == W.CHASM, (px0 + px1) / 2, torch.where(b == W.GAP, px1 + 1.2, qx0 + 1.0))
        jx = torch.where(b == W.GAP, px0 - 0.1, torch.where(b == W.JUMP, qx0 - 0.6, torch.full_like(D, 1e9)))
        z = torch.where(b == W.CHASM, zb, zr)
        x3 = torch.where(b >= W.STEP, qx1 + 0.8, torch.where(b == W.CHASM, px1 + 0.8, x2))
        flat = b == W.FLAT
        nxt = lo[:, 7, 0] - 0.7 if j == 0 else w["room_x1"][:, 2] - 1.0
        add(torch.where(flat, nxt, x1), torch.where(flat, D / 2, z))
        add(torch.where(flat, nxt, x2), torch.where(flat, D / 2, z), jx)
        add(torch.where(flat, nxt, x3), torch.where(flat, D / 2, z))
    add(w["room_x1"][:, 2] - 1.0, D / 2)
    return torch.stack(pts, 1)


def follow_routes(dev, n=256, ticks=900, seed=777, entities=False):
    env = P.Proc3DEnv(n_envs=n, hw=(16, 16), device=dev, seed=seed, episode_len=100_000)
    env.reset()
    if not entities:
        env.ent_on[:] = False
    t = env.telem()
    pts = route(t["world"])
    k = torch.zeros(n, dtype=torch.long, device=dev)
    ar = torch.arange(n, device=dev)
    reached = torch.zeros(n, pts.shape[1], dtype=torch.bool, device=dev)
    best = torch.full((n,), 1e9, device=dev)
    since = torch.zeros(n, dtype=torch.long, device=dev)
    detour = torch.zeros(n, 2, device=dev)
    dleft = torch.zeros(n, dtype=torch.long, device=dev)
    tries = torch.zeros(n, dtype=torch.long, device=dev)
    falls = torch.zeros(n, dtype=torch.long, device=dev)
    jumped = torch.zeros(n, dtype=torch.bool, device=dev)
    for step in range(ticks):
        tgt = pts[ar, k.clamp(max=pts.shape[1] - 1)]
        d = (t["pos"][:, [0, 2]] - tgt[:, :2]).norm(dim=-1)
        prog = d < best - 0.25
        best, since = torch.where(prog, d, best), torch.where(prog, 0, since + 1)
        stuck = (since > 12) & (dleft == 0)
        v = tgt[:, :2] - t["pos"][:, [0, 2]]
        side = torch.where(tries % 2 == 0, 1.0, -1.0)[:, None] * torch.stack([v[:, 1], -v[:, 0]], -1) / v.norm(dim=-1, keepdim=True).clamp(min=1e-3)
        detour = torch.where(stuck[:, None], t["pos"][:, [0, 2]] + 1.6 * side, detour)
        dleft, tries, since = torch.where(stuck, 6, (dleft - 1).clamp(min=0)), tries + stuck.long(), torch.where(stuck, 0, since)
        pad = drive(env, t, torch.where((dleft > 0)[:, None], detour, tgt[:, :2]))
        xn = t["pos"][:, 0] + t["vel"][:, 0] * P.DT
        jumpnow = ((t["pos"][:, 0] > tgt[:, 2] - 0.3) | (xn > tgt[:, 2])) & t["grounded"] & ~jumped
        pad[ar[jumpnow], 1 + env.btn_fn[jumpnow, P.JUMP]] = 1
        jumped = jumpnow
        env.step(pad)
        t = env.telem()
        falls += t["events"]["fall"].long()
        near = (t["pos"][:, [0, 2]] - tgt[:, :2]).norm(dim=-1) < 0.4
        reached[ar[near], k[near].clamp(max=pts.shape[1] - 1)] = True
        k = torch.where(near, k + 1, k)
        best = torch.where(near, torch.full_like(best, 1e9), best)
        k = torch.where(t["events"]["death"], torch.zeros_like(k), k)
    done = k >= pts.shape[1]
    w = t["world"]
    by_band = {}
    for j in range(2):
        for b in range(6):
            m = w["band"][:, j] == b
            if m.any():
                seg = reached[:, 6 if j == 0 else 11]
                by_band[f"room{j + 1} {W.BANDS[b]}"] = f"{int(seg[m].sum())}/{int(m.sum())}"
    fails = [dict(world=i, waypoint=int(k[i]), bands=[W.BANDS[b] for b in w["band"][i].tolist()], falls=int(falls[i]),
                  pos=[round(v, 2) for v in t["pos"][i].tolist()], target=[round(v, 2) for v in pts[i, min(int(k[i]), pts.shape[1] - 1), :2].tolist()],
                  cam=W.CAMS[w["cam_kind"][i]], tank=bool(w["ctrl_mode"][i])) for i in (~done).nonzero().squeeze(1).tolist()]
    return dict(worlds=n, ticks=ticks, entities=entities, finished=int(done.sum()), crossed_band_by_type=by_band,
                stuck_at_waypoint=torch.bincount(k.clamp(max=pts.shape[1]), minlength=pts.shape[1] + 1).tolist(),
                worlds_with_a_fall=int((falls > 0).sum()), deaths=int(t["health"].lt(1).sum()), switch_on=int(t["sw_on"].sum()),
                unfinished=fails if not entities else len(fails))


def bench(dev):
    res = {}
    for B in (64, 256, 512):
        env = P.Proc3DEnv(n_envs=B, hw=(112, 112), device=dev, seed=9)
        env.reset()
        env.ep_t = (torch.rand(B, generator=torch.Generator().manual_seed(B)) * env.ep_len).long()  # staggered clocks: resets at the steady-state rate
        g = torch.Generator(device=dev).manual_seed(0)
        pads = [torch.cat([torch.randint(0, 41, (B, 1), generator=g, device=dev), (torch.rand(B, env.nb, generator=g, device=dev) < 0.2).long()], 1) for _ in range(8)]
        for k in range(20):
            env.step(pads[k % 8])
        torch.cuda.synchronize()
        n = 100
        resets = int((env.ep_t + n >= env.ep_len).sum())
        t0 = time.time()
        for k in range(n):
            fr, first = env.step(pads[k % 8])
        torch.cuda.synchronize()
        dt = time.time() - t0
        res[f"B{B}"] = dict(steps_per_s=round(n * B / dt), ms_per_batch_step=round(1000 * dt / n, 2), episodes_reset_while_timed=int(resets))
        del env
        torch.cuda.empty_cache()
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/yezus/agent/runs/lab/S1-proc3d-v2/20261201")
    ap.add_argument("--only", default="gallery,episodes,mechanics,follow,bench")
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
    if "follow" in todo:
        res = dict(no_entities=follow_routes(dev), with_entities=follow_routes(dev, entities=True))
        print(json.dumps(res, indent=1))
        (out / "follow.json").write_text(json.dumps(res, indent=1))
    if "bench" in todo:
        res = dict(gpu=torch.cuda.get_device_name(0), cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), hw=[112, 112],
                   torch=torch.__version__, measured=time.strftime("%Y-%m-%d %H:%M"), load_avg=os.getloadavg(),
                   what="env.step(pad) = physics + render + HUD + auto-reset, eager PyTorch, chunk=64; 20 warm-up then 100 timed steps; "
                        "random pads (each button p=0.2); world-steps/s = B * steps / wall time; nothing else of this session ran on this GPU",
                   **bench(dev))
        print(json.dumps(res, indent=1))
        (out / "bench.json").write_text(json.dumps(res, indent=1))
