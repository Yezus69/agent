import json
import struct
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from couch.adapter.base import STICK
from couch.adapter.sm64 import BUTTONS, SPEC, Sm64
from couch.configs import load
from couch.memory.replay import Replay
from couch.memory.topomap import TopoMap
from couch.perception.encoder import Encoder
from couch.runtime import probe
from couch.runtime.actor import Actor
from couch.runtime.probe import neutral
from couch.student.model import Student

REPO = Path(__file__).resolve().parents[1]
TELEM = struct.Struct("<IhhBBhfff")
NEUTRAL = neutral(SPEC)

SIZES = np.array([n for _, kind, n in SPEC.factors for n in ([n] if kind == "grid" else [3] * n)])
START, A = 1 + BUTTONS.index("START"), 1 + BUTTONS.index("A")
CS = [1 + BUTTONS.index(k) for k in ("C_UP", "C_DOWN", "C_LEFT", "C_RIGHT")]
CELLS = [c for c in STICK.values() if c != STICK["center"]]
FWD, RIGHT = STICK["forward"], STICK["right"]
LAP, LOOP_START, LOOP_SPAN, WATER_Y, LAND_Y, NEAR = 45, 25, 90, -100, 600, 300
TAUS = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9]
SHEET = [1505, 1530, 1560, 1600, 1650, 1700, 1725, 1731, 1740, 2000, 3000, 4500]


def seg(cell, n, **btn):
    a = NEUTRAL.copy()
    a[0] = cell
    for k, v in btn.items():
        a[1 + BUTTONS.index(k)] = v
    return np.tile(a, (n, 1))


def wander(n, rng):
    rows = []
    while len(rows) < n:
        k, a = int(rng.integers(5, 16)), NEUTRAL.copy()
        a[0] = rng.choice(CELLS) if rng.random() < 0.85 else STICK["center"]
        first, u = a.copy(), rng.random()
        if u < 0.25:
            first[rng.choice(CS)] = 1
        elif u < 0.4:
            first[A] = 1
        rows += [first] + [a] * (k - 1)
    return np.stack(rows[:n])


class Scored(Sm64):
    def __init__(self, *args, **kw):
        self.rows = []
        super().__init__(*args, **kw)

    def set_pad(self, a, tap_frames=2):
        cmd = super().set_pad(a, tap_frames)
        self.rows.append(TELEM.unpack(self.telem))
        return cmd


def name(f):
    return SPEC.factors[0][0] if f == 0 else BUTTONS[f - 1]


def sidecar_row(t, wall, sc):
    f, acc = sc.get("f_star", -1), sc.get("idm_acc", [])
    return dict(
        t=t,
        wall=wall,
        version=sc.get("version"),
        updates=sc.get("updates"),
        f_star=f,
        f_star_name=name(f) if f >= 0 else None,
        idm_acc_fstar=acc[f] if 0 <= f < len(acc) else None,
        idm_acc=acc,
        stick_acc_x_chance=SIZES[0] * acc[0] if acc and acc[0] is not None else None,
        idm_armed=sc.get("idm_armed"),
        loc_cos=sc.get("loc_cos"),
    )


def drop(m, xyz, s, e, node):
    ys = xyz[s:e, 1]
    if not (ys < WATER_Y).any():
        return dict(reached_water=False)
    water = s + int(np.argmax(ys < WATER_Y))
    land = s + int(np.flatnonzero(ys[: water - s] > LAND_Y)[-1])
    ln, later = int(node[land]), node[water:e]
    wn = int(later[later != ln][0]) if (later != ln).any() else -1
    between = [int(v) for v in dict.fromkeys(node[land : water + int(np.argmax(later != ln)) + 1].tolist())]
    edge, back = m.edges.get((ln, wn)), m.edges.get((wn, ln))
    return dict(
        reached_water=True,
        land_tick=land,
        water_tick=water,
        land_node=ln,
        water_node=wn,
        land_xyz=xyz[land].tolist(),
        water_xyz=xyz[water].tolist(),
        forward_edge=edge is not None,
        forward_traversable=bool(edge[4]) if edge else None,
        reverse_edge=back is not None,
        reverse_traversable=bool(back[4]) if back else None,
        hops_water_land=m.hops(wn, ln) if wn >= 0 else None,
        hops_land_water=m.hops(ln, wn) if wn >= 0 else None,
        nodes_land_to_water=between,
    )


def revisit(node, x, z, l1, l2):
    d = np.hypot(x[l2, None] - x[None, l1], z[l2, None] - z[None, l1])
    j = d.argmin(1)
    ok = d[np.arange(len(l2)), j] < NEAR
    num, den = int((node[l2][ok] == node[l1][j[ok]]).sum()), int(ok.sum())
    return dict(num=num, den=den, frac=num / max(1, den), lap1_nodes=len(set(node[l1].tolist())))


def sweep(cfg, replay, n, cal, cs, xyz, moving, resets, l1, l2, wander_from, rng):
    hz, desc = cfg["runtime"]["tick_hz"], replay.m["desc"][:n].astype(np.float32)
    x, z = xyz[:, 0], xyz[:, 2]
    i, j = (rng.integers(wander_from, n, 20000) for _ in range(2))
    near = np.hypot(x[i] - x[j], z[i] - z[j]) < NEAR
    out = []
    for tau in TAUS:
        m = TopoMap(cfg["map"], hz)
        m.calibrate(cs, desc[cal], cal)
        m.tau_loc = tau
        node, births, mov, b0, t0 = np.full(n, -1), [], 0, 0, cal
        node[cal] = 0
        for t in range(cal + 1, n):
            if t in resets:
                m.event(4)
            node[t] = m.localize(desc[t], None, t)[0]
            mov += moving[t]
            if mov == 60 * hz:
                if t0 >= wander_from:
                    births.append(int(m.births - b0))
                b0, t0, mov = m.births, t, 0
        same = node[i] == node[j]
        out.append(
            dict(
                tau=tau,
                nodes=int(m.n_alive),
                edges=len(m.edges),
                births_per_moving_min=float(np.mean(births)) if births else None,
                wander_births=births,
                revisit=revisit(node, x, z, l1, l2),
                p_same_node_given_near=float(same[near].mean()),
                p_near_given_same_node=float(near[same].mean()) if same.any() else None,
            )
        )
    return out


def main(run, seed=1):
    cfg, run = load("sm64"), Path(run)
    rc, hz = cfg["runtime"], cfg["runtime"]["tick_hz"]
    dev = torch.device(rc["actor_device"])
    torch.cuda.set_device(dev)
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    p1 = probe.coldstart(SPEC, rc["probe"], hz, rng)
    p1[:, START] = 0
    p1 = np.concatenate([p1, seg(12, 150 * hz - len(p1))])
    loop = [seg(12, 5), seg(FWD, 10), seg(RIGHT, 138), seg(FWD, 62), seg(12, 4), seg(FWD, 1)]
    p2 = np.concatenate([*loop, seg(FWD, 5, A=2), seg(12, 100)])
    n = 540 * hz
    p3 = wander(n - len(p1) - len(p2), rng)
    script = np.concatenate([p1, p2, p3])
    enc = Encoder(dev)
    game = Scored(run / "game", seed)
    replay = Replay(run / "replay", enc.P, len(SIZES), int(SIZES.sum()), n + 16)
    (run / "pub").mkdir(parents=True, exist_ok=True)
    log = open(run / "learner.log", "w")
    cmd = [sys.executable, "-m", "couch.runtime.learner", str(run)]
    learner = subprocess.Popen(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
    t0 = time.time()
    try:
        student = Student(enc.P, enc.R, enc.C, SPEC.factors, cfg["student"]).to(dev).eval()
        actor = Actor(cfg, game, enc, student, replay, dev, run, "student", run / "pub", script)
        stats = []
        for k, p in enumerate((p1, p2, p3)):
            if k:
                game.reset()
                actor.reset_event()
            stats.append(actor.run(len(p)))
            print(f"phase {k + 1}: {stats[-1]} {actor.stats()}", flush=True)
            if k == 1:
                m = len(p1) + len(p2)
                dr = drop(actor.map, np.array(game.rows)[:, 6:9], len(p1), m, np.array(replay.m["node_id"][:m]))
        actor.close()
    finally:
        (run / "pub" / "STOP").write_text("")
        game.close()
        learner.wait(timeout=300)
        log.close()
    tel = np.array(game.rows)
    np.save(run / "telem.npy", tel)
    xyz, fl = tel[:, 6:9], tel[:, 3].astype(int)
    node, s = np.array(replay.m["node_id"][:n]), len(p1)
    l1 = np.arange(s + LOOP_START, s + LOOP_START + LAP)
    l2 = np.arange(s + LOOP_START + LAP, s + LOOP_START + LOOP_SPAN)
    cal, cs = actor.cal_t, actor.calib.samples
    minutes = [dict(t=t, births=b, tau_loc=tau) for b, t, tau in actor.minutes]
    starts = [cal] + [m["t"] for m in minutes[:-1]]
    wm = [m["births"] for m, st in zip(minutes, starts, strict=True) if st >= s + len(p2)]
    at5 = min(actor.sidecars, key=lambda r: abs(r[1] - (t0 + 300)), default=None)
    moving = replay.m["a_exposure"][:n, 0] != NEUTRAL[0]
    out = dict(
        ticks=n,
        seed=seed,
        revisit_consistency=dict(**revisit(node, xyz[:, 0], xyz[:, 2], l1, l2), lap1=[int(l1[0]), int(l1[-1])]),
        lap_nodes=[sorted(set(node[l1].tolist())), sorted(set(node[l2].tolist()))],
        one_way_drop=dr,
        one_way_drop_final_map=drop(actor.map, xyz, s, s + len(p2), node),
        calib_cos=dict(n=len(cs), **{f"p{q}": float(np.percentile(cs, q)) for q in (10, 25, 50, 90)}),
        births_per_moving_min=dict(wander=wm, mean=float(np.mean(wm)) if wm else None, minutes=minutes),
        tau_loc=dict(initial=float(np.clip(np.percentile(cs, 25), *cfg["map"]["tau_clip"])), final=actor.map.tau_loc),
        tau_merge=actor.map.tau_merge,
        sidecar_final=sidecar_row(*actor.sidecars[-1]) if actor.sidecars else None,
        sidecar_at_5min=sidecar_row(*at5) if at5 else None,
        n_swaps=len(actor.sidecars),
        learner_rc=learner.returncode,
        tick=[{k: v for k, v in st.items() if k != "swaps"} for st in stats],
        lag_ticks=actor.n_lag,
        lag_tick_list=np.flatnonzero(replay.m["lag"][:n]).tolist(),
        swap_ticks=[t for t, _, _ in actor.sidecars],
        nocontrol_ticks=actor.n_nocontrol,
        ctrl=actor.ctrl,
        map_size=dict(alive=actor.map.n_alive, next_id=actor.map.next_id, edges=len(actor.map.edges)),
        snapshots=actor.snaps,
        deaths=int((np.diff((fl & 2) > 0) == 1).sum()),
        paused_ticks=int((fl & 1).sum()),
        pre_pca_ticks=int(replay.m["pre_pca"][:n].sum()),
        sweep=sweep(cfg, replay, n, cal, cs, xyz, moving, {s, s + len(p2)}, l1, l2, s + len(p2), rng),
    )
    vw = cv2.VideoWriter(str(run / "film.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), hz, (320, 240))
    for i in range(1500, 2400):
        vw.write(cv2.imdecode(np.frombuffer(replay.jpeg(i), np.uint8), cv2.IMREAD_COLOR))
    vw.release()
    tiles = [cv2.imdecode(np.frombuffer(replay.jpeg(i), np.uint8), cv2.IMREAD_COLOR) for i in SHEET]
    for i, im in zip(SHEET, tiles, strict=True):
        cv2.putText(im, f"t={i} node={node[i]}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
    cv2.imwrite(str(run / "sheet.png"), np.vstack([np.hstack(tiles[k : k + 4]) for k in range(0, 12, 4)]))
    (run / "m1.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1)
