import numpy as np

from couch.agent.scorer import PX

FW, FH = 320.0, 240.0
DIAG = float(np.hypot(FW, FH))
RELATIONS = ("near", "touching", "on_top", "away_from", "inside")
HOLD, LAG, CONF, OVER, BAND, TOUCH = 3, 5, 0.3, 0.5, 0.25, 2.0


def box(e):
    return e[..., 2] - e[..., 4] / 2, e[..., 3] - e[..., 5] / 2, e[..., 2] + e[..., 4] / 2, e[..., 3] + e[..., 5] / 2


def overlap(a, t):
    ax0, ay0, ax1, ay1 = box(a)
    tx0, ty0, tx1, ty1 = box(t)
    iw = np.clip(np.minimum(ax1, tx1) - np.maximum(ax0, tx0), 0, None)
    ih = np.clip(np.minimum(ay1, ty1) - np.maximum(ay0, ty0), 0, None)
    return iw * ih / np.maximum(t[..., 4] * t[..., 5], 1e-6)


def cuts(T, shape, seg=None):
    c = np.zeros((T,) + shape, bool)
    c[0] = True
    if seg is not None:
        c[1:] |= np.asarray(seg)[1:] != np.asarray(seg)[:-1]
    return c


def target(rows, target_id, by="id", seg=None, conf=CONF):
    e = np.asarray(rows, np.float32)
    T, sh = e.shape[0], e.shape[1:-2]
    av = e[..., 0, :]
    aok = (av[..., 0] > 0) & (av[..., 1] == 1) & (av[..., 10] > 0)
    s = e[..., 1:, :]
    col = 0 if by == "id" else 1
    cx, cy = s[..., 2], s[..., 3]
    ok = (s[..., 0] > 0) & (s[..., col] == target_id) & (s[..., 10] > 0) & (s[..., 9] >= conf)
    ok &= (cx >= 0) & (cx < FW) & (cy >= 0) & (cy < FH) & (s[..., 4] > 0) & (s[..., 5] > 0)
    ok &= aok[..., None] & (overlap(av[..., None, :], s) <= OVER)
    same = np.zeros_like(ok)
    same[1:] = ok[1:] & ok[:-1] & (s[1:, ..., 0] == s[:-1, ..., 0]) & (s[1:, ..., 8] == s[:-1, ..., 8] + 1)
    same &= ~cuts(T, sh, seg)[..., None]
    k = np.where(same, s[..., 9], -1.0).argmax(-1)
    tg = np.take_along_axis(s, k[..., None, None], -2)[..., 0, :]
    return av, tg, same.any(-1)


def features(rows, target_id, by="id", seg=None, conf=CONF):
    av, tg, ver = target(rows, target_id, by, seg, conf)
    ax0, ay0, ax1, ay1 = box(av)
    tx0, ty0, tx1, ty1 = box(tg)
    side = np.maximum(tg[..., 4], tg[..., 5])
    gap = np.maximum.reduce([np.zeros_like(ax0), np.abs(av[..., 2] - tg[..., 2]) - (av[..., 4] + tg[..., 4]) / 2, np.abs(av[..., 3] - tg[..., 3]) - (av[..., 5] + tg[..., 5]) / 2])
    near = ver & (gap <= side)
    f = {"verified": ver, "dist": np.hypot(av[..., 2] - tg[..., 2], av[..., 3] - tg[..., 3]) / DIAG,
         "top": np.hypot(av[..., 2] - tg[..., 2], ay1 - ty0) / DIAG, "near": near, "touching": ver & (gap <= TOUCH),
         "on_top": ver & (ay1 >= ty0) & (ay1 <= ty0 + BAND * tg[..., 5]) & (av[..., 2] >= tx0) & (av[..., 2] <= tx1),
         "away_from": ver & ~near,
         "inside": ver & (av[..., 2] >= tx0) & (av[..., 2] <= tx1) & (av[..., 3] >= ty0) & (av[..., 3] <= ty1) & (av[..., 4] * av[..., 5] <= tg[..., 4] * tg[..., 5])}
    return f


def runs(on, cut):
    prev = np.r_[np.zeros((1,) + on.shape[1:], bool), on[:-1]]
    t = np.arange(len(on)).reshape((-1,) + (1,) * (on.ndim - 1))
    last = np.maximum.accumulate(np.where(on & (cut | ~prev), t, -1), 0)
    return np.where(on, t - last + 1, 0)


def relation(rows, target_id, rel, by="id", seg=None, lag=LAG, hold=HOLD, conf=CONF, sensed=None):
    f = features(rows, target_id, by, seg, conf)
    if sensed is not None:
        f["on_top"] = np.asarray(sensed, bool).reshape(f["on_top"].shape)
    T, sh = f["verified"].shape[0], f["verified"].shape[1:]
    cut = cuts(T, sh, seg)
    d = f["top"] if rel == "on_top" else f["dist"]
    ok = f["verified"]
    prog = np.zeros(d.shape, np.float32)
    if T > lag:
        c = np.cumsum(cut, 0)
        both = ok[lag:] & ok[:-lag] & (c[lag:] == c[:-lag])
        prog[lag:] = np.where(both, (d[:-lag] - d[lag:]) / lag, 0.0)
    if rel == "away_from":
        prog = -prog
    n = runs(f[rel], cut)
    return {"on": f[rel], "verified": f["verified"], "dist": d, "prog": prog, "held": n >= hold, "event": n == hold, "near": f["near"], "touching": f["touching"], "on_top": f["on_top"]}


def prices(event, prog, seg=None):
    E, Pg = (event, prog) if isinstance(event, list) else ([event], [prog])
    S = seg if isinstance(seg, list) else [seg] * len(E)
    tl, pos = [], []
    for ev, pr, sg in zip(E, Pg, S):
        ev, pr = np.asarray(ev).reshape(len(ev), -1), np.asarray(pr).reshape(len(pr), -1)
        sg = np.zeros(ev.shape, np.int64) if sg is None else np.asarray(sg).reshape(ev.shape)
        tl += [int(t - np.searchsorted(sg[:, j], sg[t, j])) for t, j in zip(*np.nonzero(ev))]
        pos.append(pr[pr > 0])
    pos = np.concatenate(pos) if pos else np.zeros(0)
    t_held = float(np.median(tl)) if tl else None
    tpu = float(1.0 / np.median(pos)) if len(pos) else 0.0
    return {"held": PX * t_held / 10 if t_held else None, "prog": PX * tpu / 10, "t_held": t_held, "ticks_per_unit": tpu, "events": len(tl)}


def reward(rows, target_id, rel, P=None, by="id", seg=None, sensed=None):
    r = relation(rows, target_id, rel, by, seg, sensed=sensed)
    P = P or prices(r["event"], r["prog"], seg)
    return P["prog"] * r["prog"] + (P["held"] or 0.0) * r["event"]
