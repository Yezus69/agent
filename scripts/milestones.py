import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from couch.adapter.base import CELLS, stick_dir  # noqa: E402
from couch.brain.perception import Eye, StreamNorm, pool, projection  # noqa: E402

CARD = ROOT / "runs/lab/B1-age01/20261201"
OUT = CARD / "milestones"
TAPES = ROOT / "runs/lab/H1-backbone/20261201/data"
T0 = ROOT / "runs/lab/T0-transfer/20261201"
NEUTRAL = 12
SHAPES = {"X": (np.float32, (64, 256)), "D": (np.float32, (16, 256)), "S": (np.float32, (64, 256)),
          "S16": (np.float16, (256, 256)), "full": (np.float16, (7168,))}
RING = np.array([stick_dir(c)[2] for c in range(CELLS)])
SECTOR = np.array([8 if stick_dir(c)[2] == 0 else int(round(math.atan2(stick_dir(c)[1], stick_dir(c)[0]) / (math.pi / 4))) % 8
                   for c in range(CELLS)])
UNIT = np.array([[stick_dir(c)[0], stick_dir(c)[1]] for c in range(CELLS)])


def load_module(path):
    s = importlib.util.spec_from_file_location(Path(path).stem, str(path))
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def jdump(path, obj):
    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, float)):
            return float(o) if math.isfinite(o) else None
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.ndarray):
            return clean(o.tolist())
        if isinstance(o, torch.Tensor):
            return clean(o.tolist())
        return o
    Path(path).write_text(json.dumps(clean(obj), indent=1))


# ---------------------------------------------------------------- encoding (the Eye's own code up to the projection)

@torch.no_grad()
def raw_clip(eye, frames):
    f = eye._prep(frames)
    eye.ring[:, :-1] = eye.ring[:, 1:].clone()
    eye.ring[:, -1] = f
    if bool(eye.refill.any()):
        eye.ring[eye.refill] = f[eye.refill][:, None].expand(-1, eye.T, -1, -1, -1)
        eye.refill[:] = False
    x = eye._encode(eye.ring).view(eye.n, eye.T // 2, eye.g, eye.g, -1)
    return pool(x[:, -1], 2) @ eye.R, pool(x[:, -1] - x[:, 0], 4) @ eye.R, x


@torch.no_grad()
def raw_still(eye, frames):
    f = eye._prep(frames)
    out = eye._encode(f[:, None].expand(-1, 2, -1, -1, -1)).view(f.shape[0], eye.g, eye.g, -1)
    return pool(out, 2) @ eye.R, out.flatten(1, 2) @ eye.R


def r1066(x):
    last, h = x[:, -1], x.shape[2] // 2
    gl = last.mean((1, 2))
    q = torch.cat([last[:, :h, :h].mean((1, 2)), last[:, :h, h:].mean((1, 2)), last[:, h:, :h].mean((1, 2)), last[:, h:, h:].mean((1, 2))], 1)
    return torch.cat([gl, x.mean((1, 2, 3)), gl - x[:, 0].mean((1, 2)), q], 1)


def memmaps(prefix, n, T, keys, n16=None):
    out = {}
    for k in keys:
        dt, shp = SHAPES[k]
        out[k] = np.lib.format.open_memmap(OUT / f"{prefix}_{k}.npy", "w+", dt, ((n16 if k == "S16" and n16 else n), T) + shp)
    return out


def decode_jpg(jpg, off, t):
    return cv2.cvtColor(cv2.imdecode(jpg[off[t]:off[t + 1]], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


@torch.no_grad()
def encode_real(dev, model, games):
    eye = Eye(dev, n_streams=16, graph=False, chunk=16, model=model)
    for g in games:
        zs = [np.load(TAPES / g / f"body_{b:02d}.npz") for b in range(16)]
        jo = [(z["jpg"], z["off"]) for z in zs]
        T = len(zs[0]["pad"])
        mm = memmaps(f"real_{g}", 16, T, ("X", "D", "S", "S16", "full"))
        eye.reset()
        t0 = time.time()
        for t in range(T):
            fr = np.stack([decode_jpg(j, o, t) for j, o in jo])
            X, D, x = raw_clip(eye, fr)
            S, S16 = raw_still(eye, fr)
            for k, v in (("X", X), ("D", D), ("S", S), ("S16", S16), ("full", r1066(x))):
                mm[k][:, t] = v.cpu().numpy().astype(mm[k].dtype)
            if t % 200 == 0:
                print(f"[real {g}] {t}/{T} {time.time() - t0:.0f}s", flush=True)
        for v in mm.values():
            v.flush()
        np.savez(OUT / f"real_{g}_meta.npz", **{k: np.stack([z[k] for z in zs]) for k in zs[0].files if k not in ("jpg", "off")})
        print(f"[real {g}] done {time.time() - t0:.0f}s", flush=True)


class Babble:
    def __init__(self, n, nb, hold, dev, seed):
        self.n, self.nb, self.p, self.dev = n, nb, 1.0 / hold, dev
        self.g = torch.Generator(device=dev).manual_seed(seed)
        self.pad = torch.zeros(n, 1 + nb, dtype=torch.long, device=dev)

    def __call__(self, first):
        r = lambda *s: torch.rand(*s, generator=self.g, device=self.dev)
        fresh = first | (r(self.n) < self.p)
        new = torch.cat([torch.randint(0, CELLS, (self.n, 1), generator=self.g, device=self.dev), (r(self.n, self.nb) < 1.0 / self.nb).long()], 1)
        self.pad = torch.where(fresh[:, None], new, self.pad)
        return self.pad, fresh


@torch.no_grad()
def encode_sim(dev, model, n, T, seeds, n16, nb=9, hold=8.0):
    v1 = load_module(CARD / "v1_learner.py")
    sims = [v1.make(n, str(dev), seeds[0], bindings="canonical", episodes=f"1:{T + 1}-{T + 1}", hw=256, n_buttons=nb),
            v1.make(n, str(dev), seeds[1], bindings="random", episodes=f"1:{T + 1}-{T + 1}", hw=256, n_buttons=nb)]
    for s in sims:
        s.reset()
    envs = [s.env for s in sims]
    B = 2 * n
    eye = Eye(dev, n_streams=B, graph=False, chunk=64, model=model)
    mm = memmaps("sim", B, T, ("X", "D", "S", "S16"), n16=2 * n16)
    keep16 = np.r_[0:n16, n:n + n16]
    bab = Babble(B, nb, hold, dev, seeds[2])
    tel = {k: np.zeros((B, T), np.float32) for k in ("x", "y", "z", "cam_yaw", "yaw", "dist_xz", "fwd", "lat", "dyaw", "pushing", "blocked", "airborne")}
    pads = np.zeros((B, T, 1 + nb), np.int16)
    fresh = np.zeros((B, T), bool)
    small = np.zeros((2 * n16, T, 128, 128, 3), np.uint8)
    first = torch.ones(B, dtype=torch.bool, device=dev)
    t0 = time.time()
    for t in range(T):
        fr = torch.cat([e.render() for e in envs])
        X, D, _ = raw_clip(eye, fr)
        S, S16 = raw_still(eye, fr)
        for k, v in (("X", X), ("D", D), ("S", S)):
            mm[k][:, t] = v.cpu().numpy()
        mm["S16"][:, t] = S16[torch.as_tensor(keep16, device=dev)].cpu().numpy().astype(np.float16)
        small[:, t] = F.interpolate(fr[torch.as_tensor(keep16, device=dev)].permute(0, 3, 1, 2).float(), (128, 128), mode="area").round().byte().permute(0, 2, 3, 1).cpu().numpy()
        pos = torch.cat([e.pos for e in envs])
        for k, v in (("x", pos[:, 0]), ("y", pos[:, 1]), ("z", pos[:, 2]), ("cam_yaw", torch.cat([e.cam_yaw for e in envs])), ("yaw", torch.cat([e.yaw for e in envs]))):
            tel[k][:, t] = v.cpu().numpy()
        pad, fr_ = bab(first)
        pads[:, t] = pad.cpu().numpy()
        fresh[:, t] = fr_.cpu().numpy()
        infos = [e.step(pad[i * n:(i + 1) * n], auto_reset=False) for i, e in enumerate(envs)]
        for k, ik in (("dist_xz", "dist_xz"), ("fwd", "actual_fwd"), ("lat", "actual_lat"), ("dyaw", "actual_dyaw"), ("pushing", "pushing"), ("blocked", "blocked"), ("airborne", "airborne")):
            tel[k][:, t] = torch.cat([i[ik].float() for i in infos]).cpu().numpy()
        first = torch.zeros(B, dtype=torch.bool, device=dev)
        if t % 32 == 0:
            print(f"[sim] {t}/{T} {time.time() - t0:.0f}s", flush=True)
    for v in mm.values():
        v.flush()
    cat = lambda name: torch.cat([getattr(e, name) for e in envs]).cpu().numpy()
    prev = np.concatenate([np.tile(np.r_[NEUTRAL, np.zeros(nb)].astype(np.int16), (B, 1, 1)), pads[:, :-1]], 1)
    np.savez(OUT / "sim_meta.npz", pad=pads, prev=prev, fresh=fresh, canon=np.r_[np.ones(n, bool), np.zeros(n, bool)], keep16=keep16,
             seeds=np.array(seeds), small=small, **tel, **{k: cat(k) for k in ("is_third", "ctrl_mode", "stick_rot", "stick_flip", "btn_map", "box_min",
                                                                                  "box_max", "move_speed", "turn_speed")})
    print(f"[sim] done {time.time() - t0:.0f}s", flush=True)


def cmd_encode(a):
    dev = torch.device(a.device)
    torch.cuda.set_device(dev)
    OUT.mkdir(parents=True, exist_ok=True)
    from transformers import VJEPA2Model
    from couch.brain.perception import NAME
    model = VJEPA2Model.from_pretrained(NAME, dtype=torch.float32, attn_implementation="sdpa").to(dev, torch.bfloat16).eval().requires_grad_(False)
    if "real" in a.what:
        encode_real(dev, model, a.games.split(","))
        (OUT / "ENC_REAL_DONE").write_text("ok")
    if "sim" in a.what:
        encode_sim(dev, model, a.worlds, a.ticks, (a.seed, a.seed + 100, a.seed + 200), a.n16)
        (OUT / "ENC_SIM_DONE").write_text("ok")


# ---------------------------------------------------------------- statistics

def boot(cl, x, y=None, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    u, inv = np.unique(cl, return_inverse=True)
    d = np.asarray(x, float) if y is None else np.asarray(x, float) - np.asarray(y, float)
    if len(d) == 0:
        return [None, None, None]
    s = np.bincount(inv, weights=d, minlength=len(u))
    c = np.bincount(inv, minlength=len(u)).astype(float)
    idx = rng.integers(0, len(u), (n, len(u)))
    bs = s[idx].sum(1) / np.maximum(c[idx].sum(1), 1)
    return [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def boot_ratio(cl, a, ma, b, mb, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    u, inv = np.unique(cl, return_inverse=True)
    sums = [np.bincount(inv, weights=w, minlength=len(u)) for w in (a * ma, ma.astype(float), b * mb, mb.astype(float))]
    idx = rng.integers(0, len(u), (n, len(u)))
    est = (sums[0].sum() / max(sums[1].sum(), 1e-9)) / (sums[2].sum() / max(sums[3].sum(), 1e-9))
    with np.errstate(invalid="ignore", divide="ignore"):
        bs = (sums[0][idx].sum(1) / np.maximum(sums[1][idx].sum(1), 1e-9)) / (sums[2][idx].sum(1) / np.maximum(sums[3][idx].sum(1), 1e-9))
    return [float(est), float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))]


def ci(z):
    z = np.asarray(z, float)
    return [float(z[0]), float(np.nanpercentile(z[1:], 2.5)), float(np.nanpercentile(z[1:], 97.5))]


def auc_count(pos, neg):
    ns = np.sort(neg)
    lo, hi = np.searchsorted(ns, pos, "left"), np.searchsorted(ns, pos, "right")
    return float((lo + 0.5 * (hi - lo)).sum())


def cluster_auc(units, names, ref=None, nboot=1000, seed=0):
    # units: list of (cluster, {name: pos scores}, {name: neg scores}); one unit per (cluster, level, gap stratum)
    cl = sorted({u[0] for u in units})
    k = {c: i for i, c in enumerate(cl)}
    num = {n: np.zeros(len(cl)) for n in names}
    den = np.zeros(len(cl))
    npos = nneg = 0
    for c, P, N in units:
        a, b = len(P[names[0]]), len(N[names[0]])
        if a == 0 or b == 0:
            continue
        den[k[c]] += a * b
        npos, nneg = npos + a, nneg + b
        for n in names:
            num[n][k[c]] += auc_count(P[n], N[n])
    has = den > 0
    if not has.any():
        return None
    rng = np.random.default_rng(seed)
    W = np.vstack([np.ones((1, len(cl))), rng.multinomial(len(cl), np.ones(len(cl)) / len(cl), size=nboot)])
    out = {"n_pos": npos, "n_neg": nneg, "clusters": int(has.sum())}
    est = {}
    for n in names:
        per = np.where(has, num[n] / np.maximum(den, 1), 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            est[n] = ((W @ num[n]) / (W @ den), (W @ per) / (W @ has.astype(float)))
        out[n] = {"auc": ci(est[n][0]), "auc_bodymean": ci(est[n][1])}
    if ref is not None:
        for n in names:
            if n != ref:
                out[n][f"minus_{ref}"] = ci(est[n][0] - est[ref][0])
                out[n][f"minus_{ref}_bodymean"] = ci(est[n][1] - est[ref][1])
    return out


def strata(gap):
    return np.searchsorted(np.array([1, 11, 31, 101, 301, 10 ** 9]), gap, side="right") - 1


def spearman(a, b):
    from scipy.stats import rankdata
    if len(a) < 10:
        return float("nan")
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


# ---------------------------------------------------------------- T0 switch-tick selector (copied verbatim from T0-transfer/20261201/grade.py)

CMAX = 40


def runlen(sec, ends=None):
    B, Tn = sec.shape
    h = np.ones((B, Tn), np.int64)
    for t in range(Tn - 2, -1, -1):
        same = sec[:, t + 1] == sec[:, t]
        if ends is not None:
            same &= ends[:, t + 1] > t + 1
        h[:, t] = np.where(same, h[:, t + 1] + 1, 1)
    return h


def window_all(x, lo, hi):
    B, Tn = x.shape
    out = np.zeros((B, Tn), bool)
    for t in range(Tn):
        a, b = t - lo, t + hi
        if a >= 0 and b < Tn:
            out[:, t] = x[:, a:b + 1].all(1)
    return out


def real_masks(meta, game, n_hold):
    pad = meta["pad"]
    sec = SECTOR[pad[..., 0]]
    B, Tn = sec.shape
    t_idx = np.arange(Tn)[None].repeat(B, 0)
    if game == "sm64":
        pos = meta["t_pos"][..., [0, 2]].astype(np.float64)
        yaw = meta["t_cam_yaw"].astype(np.int64) * (360.0 / 65536)
        lev = meta["t_level"]
        ok = lev != 1
        const = np.zeros((B, Tn), bool)
        for t in range(CMAX, Tn - 20):
            const[:, t] = (lev[:, t - CMAX:t + 21] == lev[:, t:t + 1]).all(1)
        clean = const & window_all(ok, CMAX, 20)
        ref = ok[:, 1:]
    else:
        pos = meta["t_pos"][..., :2].astype(np.float64)
        yaw = meta["t_angle"].astype(np.float64)
        lev = np.zeros((B, Tn), np.int64)
        ok = meta["t_dead"] == 0
        clean = window_all(ok, CMAX, 20)
        ref = ok[:, 1:]
    step = np.linalg.norm(np.diff(pos, axis=1), axis=-1)
    p90 = float(np.percentile(step[ref], 90))
    disp5 = np.zeros((B, Tn))
    turn5 = np.zeros((B, Tn))
    disp5[:, :-5] = np.linalg.norm(pos[:, 5:] - pos[:, :-5], axis=-1)
    turn5[:, :-5] = np.abs((yaw[:, 5:] - yaw[:, :-5] + 180) % 360 - 180)
    moved = (disp5 > 0.5 * p90) | (turn5 > 10)
    prev = np.concatenate([sec[:, :1], sec[:, :-1]], 1)
    switch = (sec != prev) & (t_idx >= 1)
    rng_ok = (t_idx >= CMAX) & (t_idx <= Tn - 21)
    hold = runlen(sec)
    base = rng_ok & clean
    prim = base & switch & (sec != 8) & (hold >= n_hold) & moved
    return dict(sec=sec, prev=prev, hold=hold, lev=lev, ok=ok, clean=clean, moved=moved, switch=switch,
                base=base, prim=prim, allsw=base & switch, p90=p90, disp5=disp5, turn5=turn5)


# ---------------------------------------------------------------- checkpoint, normalisation

def load_ckpt(path, dev):
    from couch.brain.core import Brain
    ck = torch.load(path, map_location="cpu", weights_only=False)
    brain = Brain(**ck["cfg"])
    brain.load_state_dict(ck["brain"])
    brain.to(dev).eval()
    eye = ck["eye"]
    assert torch.equal(torch.as_tensor(eye["R"]).float().cpu(), projection(0)), "stored raw tokens use projection(0); this checkpoint's Eye differs"
    return brain, eye, ck


@torch.no_grad()
def normed(raw, prior, n0, dev, dtype=torch.float16, first=None):
    S, T = raw.shape[:2]
    sn = StreamNorm(S, raw.shape[-1], n0, dev)
    sn.pmean, sn.psq, sn.pn = (torch.as_tensor(np.asarray(v), dtype=torch.float64, device=dev).clone() for v in prior)
    sn.restart()
    out = torch.empty(raw.shape, dtype=dtype, device=dev)
    for t in range(T):
        if first is not None and t > 0 and first[:, t].any():
            sn.restart(torch.as_tensor(first[:, t], device=dev))
        out[:, t] = sn(torch.as_tensor(np.ascontiguousarray(raw[:, t], np.float32), device=dev)).to(dtype)
    return out


def global_prior(raw_list):
    m = s = n = 0.0
    for r in raw_list:
        x = np.asarray(r, np.float64)
        x = x.reshape(-1, x.shape[-2], x.shape[-1])
        m = m + x.mean(1).sum(0)
        s = s + (x ** 2).mean(1).sum(0)
        n += x.shape[0]
    return [torch.as_tensor(m / n), torch.as_tensor(s / n), torch.tensor(float(n))]


# ---------------------------------------------------------------- M1: what I do changes what I see

def cellmaps():
    from couch.brain.core import MIRROR, ROT90, ROT180
    r90, r180, mir = ROT90.numpy(), ROT180.numpy(), MIRROR.numpy()
    return {"rot180": r180, "rot90": r90, "rot270": r90[r180], "mirror": mir}


def identical(a, b):
    return (a[..., 0] == b[..., 0]) & ((a[..., 1:] > 0) == (b[..., 1:] > 0)).all(-1)


def make_alts(pads, rows, H, rng, group=None, far=16, n_other=3):
    maps = cellmaps()
    N, Tn = len(rows), pads.shape[1]
    s, t = rows[:, 0], rows[:, 1]
    ex = pads[s[:, None], t[:, None] + np.arange(H)].astype(np.int64)
    out = np.repeat(ex[:, None], 5 + n_other, 1)
    for k, m in enumerate(maps.values()):
        out[:, k + 1, :, 0] = m[ex[..., 0]]
    matched = np.zeros(N, bool)
    cand = np.arange(Tn - H)
    for i in range(N):
        ok = np.abs(cand - t[i]) >= far
        if group is not None:
            ok &= group[s[i], cand] == group[s[i], t[i]]
        c0 = pads[s[i], cand, 0]
        pref = np.nonzero(ok & (RING[c0] == RING[ex[i, 0, 0]]) & (SECTOR[c0] != SECTOR[ex[i, 0, 0]]))[0]
        matched[i] = len(pref) >= n_other
        if not matched[i]:
            pref = np.nonzero(ok)[0]
        pick = cand[rng.choice(pref, n_other, replace=len(pref) < n_other)]
        out[i, 5:] = pads[s[i], pick[:, None] + np.arange(H)]
    valid = ~identical(out, ex[:, None]).all(-1)
    valid[:, 0] = True
    return out, valid, matched


@torch.no_grad()
def window_states(brain, Xn, Dn, prev, rows, c, scramble, rng):
    dev, hs, ss, ms, vs = Xn.device, [], [], [], []
    bs = int(max(8, min(256, 1536 // c)))
    ar = np.arange(c)
    for i in range(0, len(rows), bs):
        r = rows[i:i + bs]
        idx = r[:, 1:2] - c + 1 + ar[None]
        valid = idx >= 0
        idc = np.maximum(idx, 0)
        pw = prev[r[:, :1], idc].astype(np.int64)
        if scramble:
            for j in range(len(r)):
                v = np.nonzero(valid[j, :-1])[0]
                pw[j, v] = pw[j, rng.permutation(v)]
        S_, I_ = torch.as_tensor(r[:, :1], device=dev), torch.as_tensor(idc, device=dev)
        st = torch.as_tensor(np.where(valid, 0, -1), device=dev)
        o = brain(Xn[S_, I_].float(), Dn[S_, I_].float(), torch.as_tensor(pw, device=dev), st, mem=brain.w_mem is not None)
        hs.append(o[0][:, -1])
        ss.append(o[1][:, -1])
        if brain.w_mem is not None:
            m, v = brain.window(o[2], st, torch.arange(len(r), device=dev), torch.full((len(r),), c - 1, device=dev))
            ms.append(m.half())
            vs.append(v)
    return torch.cat(hs), torch.cat(ss), ((torch.cat(ms), torch.cat(vs)) if ms else None)


@torch.no_grad()
def stream_states(brain, Xn, Dn, prev, rows):
    S, T = Xn.shape[:2]
    dev = Xn.device
    st = brain.new_stream(S)
    N = len(rows)
    H = torch.zeros(N, brain.d, device=dev)
    SL = torch.zeros(N, brain.ns, brain.d, device=dev)
    M = torch.zeros(N, brain.L, 2 * brain.d, device=dev, dtype=torch.float16) if brain.w_mem is not None else None
    V = torch.zeros(N, brain.L, dtype=torch.bool, device=dev)
    pv = torch.as_tensor(prev.astype(np.int64), device=dev)
    at = {}
    for i, (s, t) in enumerate(rows):
        at.setdefault(int(t), []).append((i, int(s)))
    for t in range(T):
        h, sl = brain.step(st, Xn[:, t].float(), Dn[:, t].float(), pv[:, t], new=torch.full((S,), t == 0, device=dev))
        if t in at:
            ii = torch.as_tensor([a for a, _ in at[t]], device=dev)
            ss = torch.as_tensor([b for _, b in at[t]], device=dev)
            H[ii], SL[ii] = h[ss].float(), sl[ss].float()
            if M is not None:
                m, v = brain.memory(st)
                M[ii], V[ii] = m[ss].half(), v[ss]
    return H, SL, ((M, V) if M is not None else None)


@torch.no_grad()
def predict_k(brain, h, sl, y0, yH, cands, valid, mem=None, bs=48):
    from couch.brain.core import score
    N, K = cands.shape[:2]
    sc, l1, lmean = np.zeros((N, K, 2)), np.zeros((N, K, 2)), np.zeros((N, 2))
    for i in range(0, N, bs):
        j = slice(i, i + bs)
        n = len(range(N)[j])
        rep = lambda z: z[j].float().repeat_interleave(K, 0)
        mm = None if mem is None else (rep(mem[0]), mem[1][j].repeat_interleave(K, 0))
        pr = brain.predict(rep(h), rep(sl), torch.as_tensor(cands[j], device=h.device).flatten(0, 1), (rep(y0[0]), rep(y0[1])), mem=mm)
        v = torch.as_tensor(valid[j], device=h.device).float()
        for q, part in enumerate(("layout", "motion")):
            p = pr[part][:, -1].float().view(n, K, 16, -1)
            y, b = yH[q][j].float()[:, None], y0[q][j].float()[:, None]
            sc[j, :, q] = score(p, b, y).cpu().numpy()
            l1[j, :, q] = (p - y).abs().mean((-2, -1)).cpu().numpy()
            w = v[:, 1:, None, None]
            m = (p[:, 1:] * w).sum(1) / w.sum(1).clamp_min(1)
            lmean[j, q] = (m - y[:, 0]).abs().mean((-2, -1)).cpu().numpy()
    return sc, l1, lmean


def strict_win(sc, valid):
    alt = np.where(valid[:, 1:, None], sc[:, 1:], -np.inf)
    return (sc[:, 0] > alt.max(1)).astype(float)


def kill_cands(pads, rows, H, rng, nb):
    N = len(rows)
    ex = pads[rows[:, 0], rows[:, 1]].astype(np.int64)
    out = np.zeros((N, 64, 1 + nb), np.int64)
    for i in range(N):
        others = [c for c in range(CELLS) if c != ex[i, 0]]
        rows_ = [ex[i]] + [np.r_[c, ex[i, 1:]] for c in others]
        while len(rows_) < 64:
            r = np.r_[rng.integers(0, CELLS), (rng.random(nb) < 1.0 / nb).astype(np.int64)]
            if not identical(r, ex[i]):
                rows_.append(r)
        out[i] = np.stack(rows_)
    return np.repeat(out[:, :, None], H, 2)


def m1_dataset(brain, Xn, Dn, pads, prev, rows, cl, H, rng, group=None, stream_arm=True):
    s, t = rows[:, 0], rows[:, 1]
    dev = Xn.device
    S_, T_ = torch.as_tensor(s, device=dev), torch.as_tensor(t, device=dev)
    y0 = brain.targets(Xn[S_, T_].float(), Dn[S_, T_].float())
    yH = brain.targets(Xn[S_, T_ + H].float(), Dn[S_, T_ + H].float())
    cands, valid, matched = make_alts(pads, rows, H, rng, group)
    arms = {f"c{c}": (c, False) for c in (1, 4, 8, 16, 32, 56, 64)}
    arms["scr64"] = (64, True)
    arms["scr56"] = (56, True)
    res, st = {}, {}
    for name, (c, scr) in arms.items():
        h, sl, mem = window_states(brain, Xn, Dn, prev, rows, c, scr, rng)
        sc, l1, lmean = predict_k(brain, h, sl, y0, yH, cands, valid, mem)
        res[name] = sc
        if name == "c64":
            st = {"h": h, "sl": sl, "mem": mem, "l1": l1, "lmean": lmean}
    if stream_arm:
        Hs, SLs, Ms = stream_states(brain, Xn, Dn, prev, rows)
        res["stream"] = predict_k(brain, Hs, SLs, y0, yH, cands, valid, Ms)[0]
    zero = np.zeros_like(cands[:, :1])
    zero[..., 0] = NEUTRAL
    l1_zero = predict_k(brain, st["h"], st["sl"], y0, yH, zero, np.ones((len(rows), 1), bool), st["mem"])[1][:, 0]
    copy = np.stack([(y0[q] - yH[q]).float().abs().mean((-2, -1)).cpu().numpy() for q in range(2)], 1)
    held = (pads[s[:, None], t[:, None] + np.arange(H)] == pads[s, t][:, None]).all((-1, -2))
    kr = np.full((len(rows), 2), np.nan)
    if held.any():
        kc = kill_cands(pads, rows[held], H, rng, pads.shape[-1] - 1)
        hm = None if st["mem"] is None else (st["mem"][0][held], st["mem"][1][held])
        ksc = predict_k(brain, st["h"][held], st["sl"][held], (y0[0][held], y0[1][held]), (yH[0][held], yH[1][held]), kc, np.ones(kc.shape[:2], bool), hm, bs=12)[0]
        kr[held] = 1 + (ksc[:, 1:] > ksc[:, :1]).sum(1) + 0.5 * (ksc[:, 1:] == ksc[:, :1]).sum(1)
    pref = {name: np.where(valid[..., None], sc, -np.inf).argmax(1) for name, sc in res.items()}
    return {"rows": rows, "cl": cl, "cands": cands, "valid": valid, "matched": matched, "scores": res, "pref": pref,
            "l1_exec": st["l1"][:, 0], "l1_zero": l1_zero, "l1_meanalt": st["lmean"], "l1_copy": copy, "kill_rank": kr, "held": held}


def m1_summary(d, subsets):
    out = {}
    chance = 1.0 / d["valid"].sum(1)
    for sub, m in subsets.items():
        if m.sum() == 0:
            out[sub] = {"n": 0}
            continue
        cl = d["cl"][m]
        r = {"n": int(m.sum()), "clusters": int(len(np.unique(cl))), "chance": float(chance[m].mean()),
             "alts_ring_matched_frac": float(d["matched"][m].mean())}
        for q, part in enumerate(("layout", "motion")):
            w = {a: strict_win(sc[m][..., q:q + 1], d["valid"][m])[:, 0] for a, sc in d["scores"].items()}
            pr = {a: {"acc": boot(cl, w[a]), "minus_chance": boot(cl, w[a], chance[m])} for a in w}
            pr["c64_minus_c1"] = boot(cl, w["c64"], w["c1"])
            pr["c64_minus_scr64"] = boot(cl, w["c64"], w["scr64"])
            pr["c56_minus_c1"] = boot(cl, w["c56"], w["c1"])
            pr["c56_minus_scr56"] = boot(cl, w["c56"], w["scr56"])
            pr["pred_l1_H"] = {"W_exec": boot(cl, d["l1_exec"][m, q]), "copy": boot(cl, d["l1_copy"][m, q]), "blind_zero_pads": boot(cl, d["l1_zero"][m, q]),
                               "blind_mean_of_alts": boot(cl, d["l1_meanalt"][m, q]),
                               "W_minus_copy": boot(cl, d["l1_exec"][m, q], d["l1_copy"][m, q]),
                               "W_minus_blind_zero": boot(cl, d["l1_exec"][m, q], d["l1_zero"][m, q]),
                               "W_minus_blind_meanalt": boot(cl, d["l1_exec"][m, q], d["l1_meanalt"][m, q])}
            k = d["kill_rank"][m, q]
            ok = np.isfinite(k)
            pr["kill_rank64"] = {"n": int(ok.sum()), "median": float(np.median(k[ok])) if ok.any() else None,
                                 "mean": boot(cl[ok], k[ok]) if ok.any() else None, "top5_frac": boot(cl[ok], (k[ok] <= 5).astype(float)) if ok.any() else None}
            r[part] = pr
        out[sub] = r
    return out


def sim_rows(sm, H, c=64):
    sec, psec = SECTOR[sm["pad"][..., 0]], SECTOR[sm["prev"][..., 0]]
    S, T = sec.shape
    tt = np.arange(T)[None]
    rows = np.argwhere(sm["fresh"] & (sec != psec) & (sec != 8) & (tt >= c - 1) & (tt + H < T))
    s, t = rows[:, 0], rows[:, 1]
    cs = np.concatenate([np.zeros((S, 1)), np.cumsum(sm["dist_xz"], 1)], 1)
    dyaw = np.degrees(np.abs((sm["cam_yaw"][s, t + H] - sm["cam_yaw"][s, t] + np.pi) % (2 * np.pi) - np.pi))
    moved = (cs[s, t + H] - cs[s, t] > 0.5) | (dyaw > 10)
    third = sm["is_third"][s].astype(bool)
    noncanon = (np.abs(sm["stick_rot"][s]) > 1e-6) | (sm["stick_flip"][s] < 0) | (sm["ctrl_mode"][s] != (~third).astype(int))
    canon = sm["canon"][s]
    return rows, {"canon_all": canon, "canon_moved": canon & moved, "random_all": ~canon, "random_moved": ~canon & moved,
                  "random_noncanon_stick": ~canon & noncanon, "random_canonlike_stick": ~canon & ~noncanon,
                  "canon_third": canon & third, "canon_first": canon & ~third, "random_third": ~canon & third, "random_first": ~canon & ~third}


def real_prev(pad):
    nb = pad.shape[-1] - 1
    first = np.tile(np.r_[NEUTRAL, np.zeros(nb, int)], (pad.shape[0], 1, 1))
    return np.concatenate([first, pad[:, :-1]], 1).astype(np.int64)


def m1_eval(brain, eye, dev, H, which=("sim", "sm64", "doom"), stream_arm=True):
    rng = np.random.default_rng(1)
    n0 = float(eye.get("n0", 1.0))
    out, preds = {}, {}
    if "sim" in which:
        sm = dict(np.load(OUT / "sim_meta.npz"))
        Xn = normed(np.load(OUT / "sim_X.npy", mmap_mode="r"), eye["prior"]["x"], n0, dev)
        Dn = normed(np.load(OUT / "sim_D.npy", mmap_mode="r"), eye["prior"]["d"], n0, dev)
        rows, subsets = sim_rows(sm, H)
        d = m1_dataset(brain, Xn, Dn, sm["pad"].astype(np.int64), sm["prev"].astype(np.int64), rows, rows[:, 0], H, rng, None, stream_arm)
        out["sim"] = m1_summary(d, subsets)
        preds["sim"] = d
        del Xn, Dn
        torch.cuda.empty_cache()
    for g in [w for w in which if w in ("sm64", "doom")]:
        meta = dict(np.load(OUT / f"real_{g}_meta.npz"))
        pad = meta["pad"].astype(np.int64)
        Xn = normed(np.load(OUT / f"real_{g}_X.npy", mmap_mode="r"), eye["prior"]["x"], n0, dev)
        Dn = normed(np.load(OUT / f"real_{g}_D.npy", mmap_mode="r"), eye["prior"]["d"], n0, dev)
        mk = real_masks(meta, g, 5)
        rows = np.argwhere(mk["prim"])
        group = meta["t_level"].astype(np.int64) if g == "sm64" else (meta["t_dead"] == 0).astype(np.int64)
        d = m1_dataset(brain, Xn, Dn, pad, real_prev(pad), rows, rows[:, 0], H, rng, group, stream_arm)
        s, t = rows[:, 0], rows[:, 1]
        subsets = {"prim": np.ones(len(rows), bool), "cam_turning": mk["turn5"][s, t] > 10, "cam_still": mk["turn5"][s, t] <= 10}
        if g == "sm64":
            for lv in (6, 9, 16):
                subsets[f"level{lv}"] = meta["t_level"][s, t] == lv
        out[g] = m1_summary(d, subsets)
        out[g]["full_context_ticks_mean"] = float(np.minimum(64, t + 1).mean())
        preds[g] = d
        del Xn, Dn
        torch.cuda.empty_cache()
    return out, preds


def save_preds(path, preds):
    flat = {}
    for ds, d in preds.items():
        for k, v in d.items():
            if isinstance(v, dict):
                for a, x in v.items():
                    flat[f"{ds}__{k}__{a}"] = np.asarray(x)
            else:
                flat[f"{ds}__{k}"] = np.asarray(v)
    np.savez_compressed(path, **flat)


def m1_bars(res, real=True):
    r = res["sim"]["random_all"]["motion"]
    acc, c1, scr = r["c64"]["acc"][0], r["c1"]["acc"][0], r["scr64"]["acc"][0]
    a = res["sim"]["random_moved"]["motion"]["pred_l1_H"]
    pa = a["W_minus_copy"][2] < 0 and a["W_minus_blind_zero"][2] < 0
    lay = res["sim"]["random_moved"]["layout"]["pred_l1_H"]
    sim = {"acc_c64_random": acc, "acc_c1": c1, "acc_scr64": scr, "acc_ge_045": acc >= 0.45, "c64_minus_c1_ge_010": acc - c1 >= 0.10,
           "c64_minus_scr_ge_010": acc - scr >= 0.10, "a_motion_W_below_copy_and_blind": pa,
           "a_layout_W_below_copy_and_blind": lay["W_minus_copy"][2] < 0 and lay["W_minus_blind_zero"][2] < 0}
    sim["met"] = bool(sim["acc_ge_045"] and sim["c64_minus_c1_ge_010"] and sim["c64_minus_scr_ge_010"] and pa)
    out = {"sim": sim}
    if real and "sm64" in res and "doom" in res:
        per = {}
        for g in ("sm64", "doom"):
            m = res[g]["prim"]["motion"]
            mc, ms = m["c64"]["minus_chance"], m["c64_minus_scr64"]
            per[g] = {"acc": m["c64"]["acc"], "chance": res[g]["prim"]["chance"], "minus_chance": mc, "minus_scr": ms,
                      "full": mc[0] >= 0.15 and mc[1] > 0 and ms[1] > 0, "real_effect": mc[1] > 0}
        nfull = sum(per[g]["full"] for g in per)
        anyeff = any(per[g]["real_effect"] for g in per)
        verdict = "TRANSFERS" if nfull == 2 else "WEAK" if (nfull == 1 or anyeff) else "NOT_TRANSFERRED"
        out["real"] = per
        out["real_verdict_ignoring_sim"] = verdict
        out["verdict"] = verdict if sim["met"] else "INCONCLUSIVE"
    return out


# ---------------------------------------------------------------- M2: places persist

@torch.no_grad()
def place_codes(brain, Sn, bs=1024):
    S, T = Sn.shape[:2]
    flat = Sn.reshape(S * T, Sn.shape[2], Sn.shape[3])
    z = torch.cat([brain.place(flat[i:i + bs].float()).float() for i in range(0, S * T, bs)])
    return z.view(S, T, -1)


@torch.no_grad()
def dsym(brain, za, zb=None):
    zb = za if zb is None else zb
    d = brain.dist(za[:, None], zb[None])
    return 0.5 * (d + brain.dist(zb[None], za[:, None]))


def calib(brain, d):
    if int(brain.cal_n) == 0:
        return np.full(d.shape, np.nan)
    return brain.ticks(torch.as_tensor(d, device=brain.cal_d.device).float()).cpu().numpy()


def geodesic_grid(bmin, bmax, res=0.5, A=10.0, r=0.48):
    from scipy.sparse import coo_matrix
    n = int(round(2 * A / res))
    c = -A + (np.arange(n) + 0.5) * res
    gx, gz = np.meshgrid(c, c, indexing="ij")
    free = np.ones((n, n), bool)
    for k in range(len(bmin)):
        free &= ~((gx > bmin[k, 0] - r) & (gx < bmax[k, 0] + r) & (gz > bmin[k, 2] - r) & (gz < bmax[k, 2] + r))
    idx = np.arange(n * n).reshape(n, n)
    rs, cs, ws = [], [], []
    for di, dj in ((0, 1), (1, 0), (1, 1), (1, -1)):
        ii, jj = np.meshgrid(np.arange(max(0, -di), n - max(0, di)), np.arange(max(0, -dj), n - max(0, dj)), indexing="ij")
        ok = free[ii, jj] & free[ii + di, jj + dj]
        rs.append(idx[ii, jj][ok])
        cs.append(idx[ii + di, jj + dj][ok])
        ws.append(np.full(ok.sum(), res * math.hypot(di, dj)))
    r_, c_, w_ = (np.concatenate(z) for z in (rs, cs, ws))
    G = coo_matrix((np.r_[w_, w_], (np.r_[r_, c_], np.r_[c_, r_])), shape=(n * n, n * n)).tocsr()
    fi = np.argwhere(free)
    return G, free, fi, c, idx


def geodesic(grid, P, pairs):
    from scipy.sparse.csgraph import dijkstra
    G, free, fi, c, idx = grid
    cell = np.clip(np.round((P + 10.0) / (c[1] - c[0]) - 0.5).astype(int), 0, len(c) - 1)
    bad = ~free[cell[:, 0], cell[:, 1]]
    if bad.any():
        d2 = ((fi[None] - cell[bad][:, None]) ** 2).sum(-1)
        cell[bad] = fi[d2.argmin(1)]
    node = idx[cell[:, 0], cell[:, 1]]
    src, inv = np.unique(node[pairs[:, 0]], return_inverse=True)
    dm = dijkstra(G, indices=src)
    return dm[inv, node[pairs[:, 1]]]


TURN_BINS = ((0, 30), (30, 60), (60, 90), (90, 181))


def pair_classes(P, yaw, T, close, far, rng, K=3000):
    iu, ju = np.triu_indices(T, 1)
    E = np.linalg.norm(P[iu] - P[ju], axis=1)
    A = np.abs((yaw[iu] - yaw[ju] + 180) % 360 - 180)
    G = ju - iu
    cl, fr, sv = E < close, E >= far, A <= 20
    rev = cl & sv & (G >= 100)
    ex = np.zeros(len(G))
    w = np.nonzero(rev)[0]
    for u in np.unique(iu[w]):
        run = np.maximum.accumulate(np.linalg.norm(P[u:] - P[u], axis=1))
        m = w[iu[w] == u]
        ex[m] = run[ju[m] - u]
    cls = {f"turn_{lo}_{hi}": cl & (A >= lo) & (A < hi) for lo, hi in TURN_BINS}
    cls.update({"turn_lt60": cl & (A < 60), "a_neg": fr & sv, "f_same": cl & sv, "d_ret": rev & (ex >= far), "d_stay": rev & (ex < far), "d_neg": fr & sv & (G >= 100)})
    out = {}
    for k, m in cls.items():
        w = np.nonzero(m)[0]
        if len(w) > K:
            w = np.sort(rng.choice(w, K, replace=False))
        out[k] = dict(i=iu[w], j=ju[w], gap=G[w], dist=E[w], dyaw=A[w])
    return out


SIM_TESTS = {"cam_turn_0_30": ("turn_0_30", "a_neg"), "cam_turn_30_60": ("turn_30_60", "a_neg"), "cam_turn_60_90": ("turn_60_90", "a_neg"),
             "cam_turn_90_181": ("turn_90_181", "a_neg"), "cam_turn_lt60": ("turn_lt60", "a_neg"), "ceiling_same_view": ("f_same", "a_neg"),
             "revisit_returned": ("d_ret", "d_neg"), "revisit_stayed": ("d_stay", "d_neg")}


def units_for(store, tests, names, by_gap=True, lv_key=None):
    res = {}
    for test, (cp, cn) in tests.items():
        units = []
        for c, pr in store.items():
            P, N = pr[cp], pr[cn]
            if len(P["gap"]) == 0 or len(N["gap"]) == 0:
                continue
            lvp = P.get("lv", np.zeros(len(P["gap"]), int))
            lvn = N.get("lv", np.zeros(len(N["gap"]), int))
            sp, sn = (strata(P["gap"]), strata(N["gap"])) if by_gap else (np.zeros(len(P["gap"]), int), np.zeros(len(N["gap"]), int))
            for lv in np.unique(lvp):
                for s in np.unique(sp[lvp == lv]):
                    mp, mn = (lvp == lv) & (sp == s), (lvn == lv) & (sn == s)
                    if mp.any() and mn.any():
                        units.append((c, {n: P["sim"][n][mp] for n in names}, {n: N["sim"][n][mn] for n in names}))
        res[test] = units
    return res


def m2_sim(brain, eye, dev, rng):
    sm = dict(np.load(OUT / "sim_meta.npz"))
    n0 = float(eye.get("n0", 1.0))
    Sn = normed(np.load(OUT / "sim_S.npy", mmap_mode="r"), eye["prior"]["s"], n0, dev)
    z = place_codes(brain, Sn)
    del Sn
    S16 = np.load(OUT / "sim_S16.npy", mmap_mode="r")
    Sraw = np.load(OUT / "sim_S.npy", mmap_mode="r")
    keep16 = list(sm["keep16"])
    S, T = z.shape[:2]
    store, extra = {}, {"turn_walk": {4: [], 8: []}, "spearman": [], "consec": {k: [] for k in (1, 2, 4, 8, 16, 32)}, "near": []}
    P_all = np.stack([sm["x"], sm["z"]], -1).astype(np.float64)
    yaw_all = np.degrees(sm["cam_yaw"]).astype(np.float64)
    for s in range(S):
        d = dsym(brain, z[s]).cpu().numpy()
        dc = calib(brain, d)
        P, yaw = P_all[s], yaw_all[s]
        pr = pair_classes(P, yaw, T, 1.0, 5.0, rng)
        names = ["F"]
        frozen = {}
        if s in keep16:
            q = keep16.index(s)
            for nm, x in (("frozen_std_tok8", np.asarray(Sraw[s], np.float32)), ("frozen_std_tok16", np.asarray(S16[q], np.float32))):
                xt = torch.as_tensor(x, device=dev)
                xt = (xt - xt.mean((0, 1))) / xt.std((0, 1)).clamp_min(1e-6)
                f = F.normalize(xt, dim=-1).flatten(1)
                frozen[nm] = ((f @ f.T) / xt.shape[1]).cpu().numpy()
            names += list(frozen)
        for k, v in pr.items():
            v["sim"] = {"F": -d[v["i"], v["j"]], **{nm: m[v["i"], v["j"]] for nm, m in frozen.items()}}
            v["dcal"] = dc[v["i"], v["j"]]
        store[s] = pr
        cs = np.r_[0.0, np.cumsum(sm["dist_xz"][s])][:T]
        for k in (4, 8):
            t = np.arange(T - k)
            pk, ek = cs[t + k] - cs[t], np.linalg.norm(P[t + k] - P[t], axis=1)
            ak = np.abs((yaw[t + k] - yaw[t] + 180) % 360 - 180)
            turn, walk = (pk < 0.15) & (ak >= 20), (ek >= 0.25 * k) & (ak < 10)
            extra["turn_walk"][k].append((s, d[t, t + k], dc[t, t + k], turn, walk))
        for k in extra["consec"]:
            t = np.arange(T - k)
            extra["consec"][k].append((s, dc[t, t + k], d[t, t + k]))
        iu, ju = np.triu_indices(T, 1)
        E = np.linalg.norm(P[iu] - P[ju], axis=1)
        w = np.nonzero(E <= 10.0)[0]
        w = rng.choice(w, min(len(w), 3000), replace=False)
        geo = geodesic(geodesic_grid(sm["box_min"][s], sm["box_max"][s]), P, np.stack([iu[w], ju[w]], 1))
        dd = np.where(np.isfinite(dc[iu[w], ju[w]]), dc[iu[w], ju[w]], d[iu[w], ju[w]])
        extra["spearman"].append((s, spearman(dd, geo), spearman(dd, E[w]), dd, geo, E[w]))
        if frozen:
            wn = np.nonzero(E <= 3.0)[0]
            wn = rng.choice(wn, min(len(wn), 3000), replace=False)
            extra["near"].append((s, {"F": spearman(d[iu[wn], ju[wn]], E[wn]), **{nm: spearman(1 - m[iu[wn], ju[wn]], E[wn]) for nm, m in frozen.items()}}))
    res = {"n_streams": S, "ticks_per_stream": T, "cal_n": int(brain.cal_n)}
    third = sm["is_third"].astype(bool)
    for scope, keep in (("all", np.ones(S, bool)), ("first_person", ~third), ("third_person", third)):
        st = {s: store[s] for s in range(S) if keep[s]}
        U = units_for(st, SIM_TESTS, ["F"])
        res[scope] = {t: cluster_auc(u, ["F"]) for t, u in U.items()}
    st16 = {s: store[s] for s in keep16}
    U = units_for(st16, SIM_TESTS, ["F", "frozen_std_tok8", "frozen_std_tok16"])
    res["streams_with_16x16"] = {t: cluster_auc(u, ["F", "frozen_std_tok8", "frozen_std_tok16"], ref="frozen_std_tok8") for t, u in U.items()}
    res["near_spearman_le3m"] = {nm: boot(np.array([e[0] for e in extra["near"]]), np.array([e[1][nm] for e in extra["near"]])) for nm in extra["near"][0][1]} if extra["near"] else None
    tw = {}
    for k, lst in extra["turn_walk"].items():
        cl = np.concatenate([np.full(len(e[1]), e[0]) for e in lst])
        dr, dcl, tu, wa = (np.concatenate([e[i] for e in lst]) for i in (1, 2, 3, 4))
        tw[f"k{k}"] = {"n_turn": int(tu.sum()), "n_walk": int(wa.sum()),
                       "mean_dcal_turn": float(np.nanmean(dcl[tu])) if tu.any() else None, "mean_dcal_walk": float(np.nanmean(dcl[wa])) if wa.any() else None,
                       "ratio_dcal_turn_over_walk": boot_ratio(cl, np.nan_to_num(dcl), tu, np.nan_to_num(dcl), wa) if tu.any() and wa.any() else None,
                       "ratio_raw_turn_over_walk": boot_ratio(cl, dr, tu, dr, wa) if tu.any() and wa.any() else None}
    res["turn_vs_walk"] = tw
    sp = extra["spearman"]
    res["spearman_within_10m"] = {"per_stream_geodesic": boot(np.array([e[0] for e in sp]), np.array([e[1] for e in sp])),
                                  "per_stream_euclid": boot(np.array([e[0] for e in sp]), np.array([e[2] for e in sp])),
                                  "pooled_geodesic": spearman(np.concatenate([e[3] for e in sp]), np.concatenate([e[4] for e in sp])),
                                  "pairs": int(sum(len(e[3]) for e in sp))}
    cc = {}
    for k, lst in extra["consec"].items():
        v = np.concatenate([e[1] for e in lst])
        cc[f"dt{k}"] = {"median_dcal": float(np.nanmedian(v)) if np.isfinite(v).any() else None,
                        "q25_q75": [float(np.nanpercentile(v, 25)), float(np.nanpercentile(v, 75))] if np.isfinite(v).any() else None,
                        "median_raw_d": float(np.median(np.concatenate([e[2] for e in lst])))}
    res["consecutive"] = cc
    return res, store, z


def m2_sim_bars(r):
    g = lambda t, s="all": (r[s][t] or {}).get("F", {}).get("auc", [None])[0]
    tw = r["turn_vs_walk"]["k8"]["ratio_dcal_turn_over_walk"]
    med8 = r["consecutive"]["dt8"]["median_dcal"]
    b = {"a_camera_turn_lt60_auc": g("cam_turn_lt60"), "a_camera_turn_lt60_ge_075": (g("cam_turn_lt60") or 0) >= 0.75,
         "a_camera_turn_ge90_auc_diagnostic": g("cam_turn_90_181"), "a_camera_turn_ge90_ge_075_original_bar": (g("cam_turn_90_181") or 0) >= 0.75,
         "revisit_auc": g("revisit_returned"), "revisit_ge_085": (g("revisit_returned") or 0) >= 0.85,
         "turn_walk_ratio_k8": tw, "turn_walk_le_025": tw is not None and tw[0] <= 0.25,
         "turn_walk_ratio_k8_raw_distance": r["turn_vs_walk"]["k8"]["ratio_raw_turn_over_walk"],
         "turn_walk_note": "calibrated ticks are quantised to multiples of 4 with a floor of 4 (training stills every 4th tick), so a perfect code reads about 4 vs 8 at k=8 (ratio 0.5); the raw-distance ratio is the interpretable number",
         "spearman_geodesic": r["spearman_within_10m"]["per_stream_geodesic"][0], "spearman_ge_06": (r["spearman_within_10m"]["per_stream_geodesic"][0] or 0) >= 0.6,
         "consec8_median_dcal": med8, "consec8_in_4_16": med8 is not None and 4 <= med8 <= 16}
    return b


REAL_TESTS = {"cam_turn_0_30": ("turn_0_30", "a_neg"), "cam_turn_30_60": ("turn_30_60", "a_neg"), "cam_turn_60_90": ("turn_60_90", "a_neg"),
              "cam_turn_90_181": ("a_pos", "a_neg"), "cam_turn_lt60": ("turn_lt60", "a_neg"), "ceiling": ("f_same", "a_neg"),
              "c_hud": ("c_pos", "c_neg"), "d_revisit": ("d_ret", "d_neg"), "d_stayed": ("d_stay", "d_neg")}
FROZEN = (("raw", "tok8"), ("std", "tok8"), ("raw", "pool"), ("std", "pool"), ("pstd", "tok4"))


def m2_real(brain, eye, dev, rng, games=("sm64", "doom")):
    PB = load_module(CARD / "place_baseline/place_baseline.py")
    metas = {g: PB.load_meta(g) for g in ("sm64", "doom")}
    for g, M in metas.items():
        M["close"] = M["v95"]
        M["far"] = (PB.FAR_SM64[0] * M["v95"] / metas["sm64"]["v95"], PB.FAR_SM64[1] * M["v95"] / metas["sm64"]["v95"])
    n0 = float(eye.get("n0", 1.0))
    res, stores = {}, {}
    for g in games:
        M = metas[g]
        Sn = normed(np.load(OUT / f"real_{g}_S.npy", mmap_mode="r"), eye["prior"]["s"], n0, dev)
        z = place_codes(brain, Sn)
        del Sn
        t8 = np.load(T0 / f"real_{g}_static8.npy", mmap_mode="r")
        t4 = np.load(T0 / f"real_{g}_static.npy", mmap_mode="r")
        nS = np.load(OUT / f"real_{g}_S.npy", mmap_mode="r")
        n16 = np.load(OUT / f"real_{g}_S16.npy", mmap_mode="r")
        store = {}
        for b in range(16):
            got = PB.body_pairs(M, b, rng)
            if got is None:
                continue
            idx, pr = got
            P, L, Y, Hh = M["pos"][b, idx], M["lv"][b, idx], M["yaw"][b, idx], M["hud"][b, idx]
            iu, ju = np.triu_indices(len(idx), 1)
            k = L[iu] == L[ju]
            iu, ju = iu[k], ju[k]
            E = np.linalg.norm(P[iu] - P[ju], axis=1)
            A = np.abs(Y[iu] - Y[ju]) % 360
            A = np.minimum(A, 360 - A)
            SH = (Hh[iu] == Hh[ju]).all(1)
            for lo, hi in TURN_BINS[:3] + ((0, 60),):
                w = np.nonzero((E < M["close"]) & SH & (A >= lo) & (A < hi))[0]
                if len(w) > PB.K:
                    w = np.sort(rng.choice(w, PB.K, replace=False))
                pr[f"turn_{lo}_{hi}" if hi != 60 or lo != 0 else "turn_lt60"] = dict(i=iu[w], j=ju[w], gap=idx[ju[w]] - idx[iu[w]], lv=L[iu[w]], ti=idx[iu[w]], tj=idx[ju[w]], dyaw=A[w], dist=E[w])
            d = dsym(brain, z[b, torch.as_tensor(idx, device=dev)]).cpu().numpy()
            sims = {"F": -d}
            for nrm, lay in FROZEN:
                x = torch.as_tensor(np.asarray(t8[b])[idx] if lay != "tok4" else np.asarray(t4[b])[idx], dtype=torch.float32, device=dev)
                sims[f"t0_{nrm}-{lay}"] = PB.sims(x, nrm, lay).cpu().numpy()
            for nm, arr in (("eye256_std-tok8", nS), ("eye256_std-tok16", n16)):
                x = torch.as_tensor(np.asarray(arr[b])[idx], dtype=torch.float32, device=dev)
                sims[nm] = PB.sims(x, "std", "tok8").cpu().numpy()
            dc = calib(brain, d)
            for c, v in pr.items():
                if isinstance(v, dict) and "i" in v and c != "sp":
                    v["sim"] = {n: m[v["i"], v["j"]] for n, m in sims.items()}
                    v["dcal"] = dc[v["i"], v["j"]]
            store[b] = {c: v for c, v in pr.items() if isinstance(v, dict) and "i" in v and c != "sp"}
            del sims
        names = list(next(iter(store.values()))["a_pos"]["sim"])
        U = units_for(store, REAL_TESTS, names)
        r = {t: cluster_auc(u, names, ref="F") for t, u in U.items()}
        U = units_for(store, {"b_1s_vs_10s": ("t_pos", "t_neg")}, names, by_gap=False)
        r["b_1s_vs_10s"] = cluster_auc(U["b_1s_vs_10s"], names, ref="F")
        res[g] = r
        stores[g] = store
    return res, stores


def m2_real_bars(res):
    out = {}
    for g, r in res.items():
        out[g] = {}
        for test in ("cam_turn_lt60", "cam_turn_90_181"):
            e = r.get(test)
            if e is None:
                out[g][test] = None
                continue
            fz = {n: v["auc"][0] for n, v in e.items() if isinstance(v, dict) and n.startswith(("t0_", "eye256_"))}
            best = max(fz, key=fz.get)
            diff = e[best]["minus_F"]
            diff_bm = e[best]["minus_F_bodymean"]
            out[g][test] = {"F_auc": e["F"]["auc"], "F_auc_bodymean": e["F"]["auc_bodymean"], "best_frozen": best, "best_frozen_auc": e[best]["auc"],
                            "best_minus_F": diff, "best_minus_F_bodymean": diff_bm, "F_beats_best_with_CI": bool(diff[2] < 0 and diff_bm[2] < 0)}
    for test in ("cam_turn_lt60", "cam_turn_90_181"):
        out[f"met_{test}_both_games"] = all((out[g].get(test) or {}).get("F_beats_best_with_CI", False) for g in res)
    return out


# ---------------------------------------------------------------- R0 / R2 / R0b (no checkpoint)

def r1066_rows(meta, g, stride=1):
    pad, pos, first = meta["pad"], meta["t_pos"].astype(np.float64), meta["first"]
    B, T = pad.shape[:2]
    ring, ux, uy = RING[pad[..., 0]], UNIT[pad[..., 0], 0], UNIT[pad[..., 0], 1]
    rows = []
    for b in range(B):
        for t in range(16, T - 6, stride):
            if first[b, t - 8:t + 6].any():
                continue
            if g == "sm64":
                lv = meta["t_level"][b]
                if lv[t] not in (6, 9, 16) or not (lv[t - 6:t + 6] == lv[t]).all():
                    continue
                dp, df = pos[b, t] - pos[b, t - 5], pos[b, t + 5] - pos[b, t]
                cam = meta["t_cam_yaw"][b].astype(np.float64) * 360 / 65536
                dyaw = (cam[t] - cam[t - 5] + 180) % 360 - 180
                dpast, dfut = math.hypot(dp[0], dp[2]), math.hypot(df[0], df[2])
                push = bool((ring[b, t - 5:t] >= 1).all())
                lim, mov, yl = 25.0, 100.0, 8.0
                held = bool((pad[b, t - 5:t, 0] == pad[b, t - 5, 0]).all())
                c = 0 if ring[b, t - 5] == 0 else 1 + int(math.floor(((math.atan2(uy[b, t - 5], ux[b, t - 5]) + math.pi) / (2 * math.pi) * 8 + 0.5) % 8))
            else:
                if meta["t_dead"][b, t - 5:t + 2].any():
                    continue
                dp, df = pos[b, t] - pos[b, t - 5], pos[b, t + 5] - pos[b, t]
                ang = meta["t_angle"][b].astype(np.float64)
                dyaw = (ang[t] - ang[t - 5] + 180) % 360 - 180
                dpast, dfut = math.hypot(dp[0], dp[1]), math.hypot(df[0], df[1])
                push = bool(((np.abs(uy[b, t - 5:t]) > 0.3) & (ring[b, t - 5:t] >= 1)).all() or (pad[b, t - 5:t, 4] > 0).all() or (pad[b, t - 5:t, 5] > 0).all())
                lim, mov, yl = 20.0, 80.0, 10.0
                held = bool((pad[b, t - 5:t] == pad[b, t - 5]).all())
                p5 = pad[b, t - 5]
                c = 5 if p5[4] > 0 else 6 if p5[5] > 0 else 0 if ring[b, t - 5] == 0 else (1 if uy[b, t - 5] > 0 else 2) if abs(uy[b, t - 5]) >= abs(ux[b, t - 5]) else (4 if ux[b, t - 5] > 0 else 3)
            blk = push and dpast < lim and dfut < lim
            rows.append((b, t, dpast, dyaw, push and ((dpast < lim and dfut < lim) or dpast > mov), blk, abs(dyaw) < yl, held, c))
    r = np.array(rows, dtype=np.float64)
    return {"b": r[:, 0].astype(int), "t": r[:, 1].astype(int), "speed": r[:, 2], "dyaw": r[:, 3], "blk_row": r[:, 4] > 0, "blocked": r[:, 5] > 0,
            "matched": r[:, 6] > 0, "held": r[:, 7] > 0, "cls": r[:, 8].astype(int)}


def probe_logreg(Xtr, ytr, cl_tr, dev, wds=(1e-3, 1e-2, 1e-1, 1.0)):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Z = (Xtr - mu) / sd
    y = torch.as_tensor(ytr, dtype=torch.float32, device=dev)

    def solve(X, yy, wd):
        w = torch.zeros(X.shape[1], device=dev, requires_grad=True)
        b = torch.zeros(1, device=dev, requires_grad=True)
        pw = ((yy == 0).sum().clamp(min=1) / (yy == 1).sum().clamp(min=1)).clamp(0.2, 5.0)
        opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=60, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(X @ w + b, yy, pos_weight=pw) + 0.5 * wd * (w @ w)
            loss.backward()
            return loss
        opt.step(closure)
        return w.detach(), b.detach()
    u = np.unique(cl_tr)
    half = np.isin(cl_tr, u[: len(u) // 2])
    best, bwd = -1, wds[0]
    for wd in wds:
        w, b = solve(Z[half], y[half], wd)
        a = roc(ytr[~half], (Z[~half] @ w + b).cpu().numpy())
        if a > best:
            best, bwd = a, wd
    w, b = solve(Z, y, bwd)
    return lambda X: (((X - mu) / sd) @ w + b).cpu().numpy()


def roc(y, s):
    y = np.asarray(y).astype(bool)
    if y.all() or (~y).all():
        return float("nan")
    return auc_count(s[y], s[~y]) / (y.sum() * (~y).sum())


def boot_auc(cl, y, s, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    u = np.unique(cl)
    est = roc(y, s)
    bs = []
    for _ in range(n):
        pick = rng.choice(u, len(u))
        m = np.concatenate([np.nonzero(cl == c)[0] for c in pick])
        bs.append(roc(y[m], s[m]))
    return [est, float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))]


def tok_feat(Xn, Dn):
    S = Xn.shape[0]
    xp = Xn.reshape(S, 2, 4, 2, 4, -1).mean((2, 4)).reshape(S, -1)
    return torch.cat([Dn.reshape(S, -1), xp], 1)


def fixed_norm(prior, dev):
    pm, psq = (torch.as_tensor(v, dtype=torch.float32, device=dev) for v in prior[:2])
    sd = (psq - pm * pm).clamp_min(0).add(1e-6).sqrt()
    return lambda x: (x - pm) / sd


def cmd_r0(a):
    dev = torch.device(a.device)
    sm = dict(np.load(OUT / "sim_meta.npz"))
    Xr, Dr = np.load(OUT / "sim_X.npy", mmap_mode="r"), np.load(OUT / "sim_D.npy", mmap_mode="r")
    S, T = sm["pad"].shape[:2]
    cs = np.concatenate([np.zeros((S, 1)), np.cumsum(sm["dist_xz"], 1)], 1)
    cy = np.concatenate([np.zeros((S, 1)), np.cumsum(np.degrees(sm["dyaw"]), 1)], 1)
    cp = np.concatenate([np.zeros((S, 1)), np.cumsum(sm["pushing"], 1)], 1)
    rows = []
    for t in range(8, T - 6):
        past, fut, yaw5, push = cs[:, t] - cs[:, t - 5], cs[:, t + 5] - cs[:, t], np.abs(cy[:, t] - cy[:, t - 5]), cp[:, t] - cp[:, t - 5] >= 5
        blk, mov = push & (yaw5 < 8) & (past < 0.25) & (fut < 0.25), push & (yaw5 < 8) & (past > 1.0)
        for s in np.nonzero(blk | mov)[0]:
            rows.append((s, t, blk[s]))
    rows = np.array(rows)
    test = rows[:, 0] % 4 == 3
    trs = np.unique(rows[~test, 0])
    prior = {k: global_prior([r[s] for s in trs]) for k, r in (("x", Xr), ("d", Dr))}
    real = {}
    for g in ("sm64", "doom"):
        meta = dict(np.load(OUT / f"real_{g}_meta.npz"))
        rr = r1066_rows(meta, g)
        real[g] = (rr, np.load(OUT / f"real_{g}_X.npy", mmap_mode="r"), np.load(OUT / f"real_{g}_D.npy", mmap_mode="r"))
    out = {"sim_rows": {"train_blocked": int(rows[~test, 2].sum()), "train_moving": int((~rows[~test, 2].astype(bool)).sum()),
                        "test_blocked": int(rows[test, 2].sum()), "test_moving": int((~rows[test, 2].astype(bool)).sum())},
           "definition": "sim: pushing (decoded command) for all of [t-5,t), |yaw change| < 8 deg, blocked = path < 0.25 m over [t-5,t) and [t,t+5), moving = path > 1.0 m over [t-5,t); real: R1066 definitions (scripts/h1_probes.py), matched yaw"}
    for arm in ("none", "fixed_sim", "per_stream"):
        def feats(Xraw, Draw, ss, tt):
            if arm == "per_stream":
                Xn = normed(Xraw, prior["x"], 1.0, dev, torch.float32)
                Dn = normed(Draw, prior["d"], 1.0, dev, torch.float32)
                Si, Ti = torch.as_tensor(ss, device=dev), torch.as_tensor(tt, device=dev)
                return tok_feat(Xn[Si, Ti], Dn[Si, Ti])
            fx, fd = (fixed_norm(prior["x"], dev), fixed_norm(prior["d"], dev)) if arm == "fixed_sim" else (lambda x: x, lambda x: x)
            x = torch.as_tensor(np.stack([Xraw[s, t] for s, t in zip(ss, tt)]), device=dev)
            d = torch.as_tensor(np.stack([Draw[s, t] for s, t in zip(ss, tt)]), device=dev)
            return tok_feat(fx(x), fd(d))
        Fs = feats(Xr, Dr, rows[:, 0], rows[:, 1])
        ys = rows[:, 2].astype(bool)
        pr = probe_logreg(Fs[torch.as_tensor(~test, device=dev)], ys[~test], rows[~test, 0], dev)
        r = {"sim_heldout_auc": boot_auc(rows[test, 0], ys[test], pr(Fs[torch.as_tensor(test, device=dev)]))}
        for g, (rr, Xg, Dg) in real.items():
            m = rr["blk_row"] & rr["matched"]
            Fg = feats(Xg, Dg, rr["b"][m], rr["t"][m])
            sc = pr(Fg)
            r[f"real_{g}_matched_yaw_auc"] = boot_auc(rr["b"][m], rr["blocked"][m], sc)
            r[f"real_{g}_n"] = [int(rr["blocked"][m].sum()), int((~rr["blocked"][m]).sum())]
            m2 = rr["blk_row"]
            r[f"real_{g}_all_yaw_auc"] = boot_auc(rr["b"][m2], rr["blocked"][m2], pr(feats(Xg, Dg, rr["b"][m2], rr["t"][m2])))
        out[arm] = r
        print(arm, json.dumps(r), flush=True)
        torch.cuda.empty_cache()
    out["bar_published_R0"] = "per-stream SM64 matched-yaw AUC >= 0.75 and >= both other variants; Doom >= 0.95"
    jdump(OUT / "r0.json", out)


def ridge(Xtr, Ytr, Xte, dev, alphas=(1e-2, 1e-1, 1.0, 10.0, 100.0)):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    Y = torch.as_tensor(Ytr, dtype=torch.float32, device=dev).reshape(len(Ytr), -1)

    def solve(X, y, al):
        n, d = X.shape
        if n < d:
            K = X @ X.T
            K.diagonal().add_(al * n)
            return X.T @ torch.linalg.solve(K, y)
        M = X.T @ X
        M.diagonal().add_(al * n)
        return torch.linalg.solve(M, X.T @ y)
    h = len(A) // 2
    best, ba = float("inf"), alphas[0]
    for al in alphas:
        w = solve(A[:h], Y[:h] - Y[:h].mean(0), al)
        e = float(((A[h:] @ w + Y[:h].mean(0) - Y[h:]) ** 2).mean())
        if e < best:
            best, ba = e, al
    w = solve(A, Y - Y.mean(0), ba)
    return (B @ w + Y.mean(0)).cpu().numpy()


def multiclass(Xtr, ytr, Xte, n_cls, dev, wds=(1e-3, 1e-2, 1e-1, 1.0)):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    y = torch.as_tensor(ytr, device=dev).long()

    def solve(X, yy, wd):
        w = torch.zeros(X.shape[1], n_cls, device=dev, requires_grad=True)
        b = torch.zeros(n_cls, device=dev, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=60, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = F.cross_entropy(X @ w + b, yy) + 0.5 * wd * (w * w).sum()
            loss.backward()
            return loss
        opt.step(closure)
        return w.detach(), b.detach()
    h = len(A) // 2
    best, bwd = float("inf"), wds[0]
    for wd in wds:
        w, b = solve(A[:h], y[:h], wd)
        ce = float(F.cross_entropy(A[h:] @ w + b, y[h:]))
        if ce < best:
            best, bwd = ce, wd
    w, b = solve(A, y, bwd)
    return (B @ w + b).argmax(1).cpu().numpy()


def r2_feats(kind, full, Xr, Dr, b, t, dev):
    if kind.startswith("full"):
        f = torch.as_tensor(np.stack([full[i, j] for i, j in zip(b, t)]).astype(np.float32), device=dev)
        return f if kind == "full7168_r1066" else torch.cat([f[:, :1024], f[:, 2048:]], 1)
    X = torch.as_tensor(np.stack([Xr[i, j] for i, j in zip(b, t)]), device=dev)
    D = torch.as_tensor(np.stack([Dr[i, j] for i, j in zip(b, t)]), device=dev)
    if kind == "stored20480_proj":
        return torch.cat([X.flatten(1), D.flatten(1)], 1)
    q = X.reshape(len(b), 2, 4, 2, 4, -1).mean((2, 4)).flatten(1)
    return torch.cat([X.mean(1), D.mean(1), q], 1)


def cmd_r2(a):
    dev = torch.device(a.device)
    kinds = ("full7168_r1066", "full6144_matched", "proj1536_matched", "stored20480_proj")
    out = {"note": "train even bodies, test odd bodies (R1066 split); rows every tick 16..T-7 per R1066 label rules; full = 16x16x1024 V-JEPA 2 tokens pooled as R1066; "
                   "proj1536 = the same pooled quantities through the fixed 1024->256 projection (computable from the stored X, D); stored20480 = every stored X (8x8x256) and D (4x4x256) value",
           "bars_published_R2": "within 0.02 AUC, 0.05 R^2, 3 pp of full"}
    for g in ("sm64", "doom"):
        meta = dict(np.load(OUT / f"real_{g}_meta.npz"))
        rr = r1066_rows(meta, g)
        full = np.load(OUT / f"real_{g}_full.npy", mmap_mode="r")
        Xr, Dr = np.load(OUT / f"real_{g}_X.npy", mmap_mode="r"), np.load(OUT / f"real_{g}_D.npy", mmap_mode="r")
        tr, te = rr["b"] % 2 == 0, rr["b"] % 2 == 1
        res, preds = {}, {}
        for kind in kinds:
            Fa = r2_feats(kind, full, Xr, Dr, rr["b"], rr["t"], dev)
            Ttr, Tte = torch.as_tensor(tr, device=dev), torch.as_tensor(te, device=dev)
            p = {}
            pe = ridge(Fa[Ttr], np.stack([rr["speed"][tr], rr["dyaw"][tr]], 1), Fa[Tte], dev)
            p["speed"], p["dyaw"] = pe[:, 0], pe[:, 1]
            mh = rr["held"]
            p["invdyn"] = multiclass(Fa[torch.as_tensor(tr & mh, device=dev)], rr["cls"][tr & mh], Fa[torch.as_tensor(te & mh, device=dev)], 9 if g == "sm64" else 7, dev)
            mb = rr["blk_row"]
            pr = probe_logreg(Fa[torch.as_tensor(tr & mb, device=dev)], rr["blocked"][tr & mb], rr["b"][tr & mb], dev)
            p["blk"] = pr(Fa[torch.as_tensor(te & mb, device=dev)])
            preds[kind] = p
            del Fa
            torch.cuda.empty_cache()
        cl = rr["b"]
        tgt = {"speed": rr["speed"][te], "dyaw": rr["dyaw"][te], "invdyn": rr["cls"][te & rr["held"]], "blk": rr["blocked"][te & rr["blk_row"]]}
        cls_ = {"speed": cl[te], "dyaw": cl[te], "invdyn": cl[te & rr["held"]], "blk": cl[te & rr["blk_row"]]}
        metric = {"speed": lambda y, p: 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum(), "dyaw": lambda y, p: 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum(),
                  "invdyn": lambda y, p: float((y == p).mean()), "blk": roc}
        rng = np.random.default_rng(0)
        for task in tgt:
            u = np.unique(cls_[task])
            picks = [u] + [rng.choice(u, len(u)) for _ in range(1000)]
            vals = {k: [] for k in kinds}
            for pk in picks:
                m = np.concatenate([np.nonzero(cls_[task] == c)[0] for c in pk])
                for k in kinds:
                    vals[k].append(metric[task](tgt[task][m], preds[k][task][m]))
            res[task] = {"n_test": int(len(tgt[task])), "n_test_bodies": int(len(u))}
            for k in kinds:
                v = np.array(vals[k], float)
                res[task][k] = ci(v)
                if k != "full7168_r1066":
                    res[task][f"{k}_minus_full7168"] = ci(v - np.array(vals["full7168_r1066"], float))
                if k in ("proj1536_matched", "stored20480_proj"):
                    res[task][f"{k}_minus_full6144"] = ci(v - np.array(vals["full6144_matched"], float))
        out[g] = res
        print(g, json.dumps(res)[:2000], flush=True)
    jdump(OUT / "r2.json", out)


def fit_t0(X, Y, dev, iters=400, wd=1e-3):
    W = torch.zeros(X.shape[1], 8, device=dev, requires_grad=True)
    b = torch.zeros(8, device=dev, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=1e-2)
    for _ in range(iters):
        loss = F.cross_entropy(X @ W + b, Y) + wd * (W ** 2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return W.detach(), b.detach()


def held_from(pad, first=None):
    E, Tn = pad.shape[:2]
    same = np.ones((E, Tn), int)
    for t in range(Tn - 2, -1, -1):
        ok = (pad[:, t + 1] == pad[:, t]).all(-1)
        if first is not None:
            ok &= ~first[:, t + 1]
        same[:, t] = np.where(ok, same[:, t + 1] + 1, 1)
    return same


def cmd_r0b(a):
    dev = torch.device(a.device)
    K = 5
    R = projection(0).to(dev)
    real = {}
    for g in ("sm64", "doom"):
        meta = dict(np.load(OUT / f"real_{g}_meta.npz"))
        mk = real_masks(meta, g, K)
        ticks = np.argwhere(mk["prim"])
        real[g] = (meta, mk, ticks, np.load(OUT / f"real_{g}_D.npy", mmap_mode="r"))
    out = {"definition": "linear 8-way readout of the stick sector from the Eye's motion tokens D (4x4x256, fixed projection) at t+5; sim rows: pad held >= 5 ticks from t, no buttons, "
                         "stick not centre (T0 probes.py selection); real rows: T0 pre-registered primary switch ticks; probe = T0 probes.py fit (Adam 400 it, wd 1e-3, sim-train standardisation)"}
    sources = {}
    for tag in ("C", ""):
        pad, first, tags = np.load(T0 / f"sim{tag}_pad.npy"), np.load(T0 / f"sim{tag}_first.npy"), np.load(T0 / f"sim{tag}_tags.npy")
        dl = np.load(T0 / f"sim{tag}_delta.npy", mmap_mode="r")
        E, Tn = first.shape
        Draw = np.zeros((E, Tn, 16, 256), np.float32)
        for e in range(E):
            Draw[e] = (torch.as_tensor(np.asarray(dl[e], np.float32), device=dev) @ R).cpu().numpy()
        canon = (np.abs(tags[..., 1]) < 1e-6) & (tags[..., 2] > 0)
        sec = SECTOR[pad[..., 0]]
        same = held_from(pad, first)
        sel = np.zeros((E, Tn), bool)
        sel[:, 8:Tn - K - 1] = True
        for t in range(8, Tn - K - 1):
            sel[:, t] &= ~first[:, t + 1:t + K + 1].any(1)
        sel &= (same >= K) & (sec != 8) & (pad[..., 1:].sum(-1) == 0) & canon
        env = np.arange(E)[:, None].repeat(Tn, 1)
        sources[f"T0_sim{tag or 'A'}_112px"] = dict(Draw=Draw, first=first, sec=sec, sel=sel, train=env < 112, mode=tags[..., 0] > 0.5)
    sm = dict(np.load(OUT / "sim_meta.npz"))
    can = np.nonzero(sm["canon"])[0]
    Dm = np.load(OUT / "sim_D.npy", mmap_mode="r")
    pad = sm["pad"][can]
    sec = SECTOR[pad[..., 0]]
    E, Tn = sec.shape
    sel = (held_from(pad) >= K) & (sec != 8) & (pad[..., 1:].sum(-1) == 0)
    sel[:, :8] = False
    sel[:, Tn - K - 1:] = False
    sources["this_sim_256px_canonical"] = dict(Draw=np.asarray(Dm[can]), first=np.zeros((E, Tn), bool), sec=sec, sel=sel,
                                               train=(np.arange(E) < int(0.75 * E))[:, None].repeat(Tn, 1), mode=(sm["ctrl_mode"][can] == 1)[:, None].repeat(Tn, 1))
    for sname, src in sources.items():
        trn = np.unique(np.nonzero(src["train"])[0])
        prior = global_prior([src["Draw"][e] for e in trn])
        for arm in ("raw", "streamnorm"):
            Dn = src["Draw"] if arm == "raw" else normed(src["Draw"], prior, 1.0, dev, torch.float32, first=src["first"]).cpu().numpy()
            real_n = {g: (np.asarray(v[3], np.float32) if arm == "raw" else normed(v[3], prior, 1.0, dev, torch.float32).cpu().numpy()) for g, v in real.items()}
            for subset in ("tank", "camrel", "all"):
                msk = src["sel"] & (src["mode"] if subset == "tank" else ~src["mode"] if subset == "camrel" else True)
                tr, te = np.argwhere(msk & src["train"]), np.argwhere(msk & ~src["train"])
                if len(tr) < 50 or len(te) < 10:
                    continue
                f = lambda arr, e, t: torch.as_tensor(np.stack([arr[i, j + K] for i, j in zip(e, t)]), device=dev).flatten(1)
                Xtr = f(Dn, tr[:, 0], tr[:, 1])
                mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-3
                W, b = fit_t0((Xtr - mu) / sd, torch.as_tensor(src["sec"][tr[:, 0], tr[:, 1]], device=dev), dev)
                pte = (((f(Dn, te[:, 0], te[:, 1]) - mu) / sd) @ W + b).argmax(1).cpu().numpy()
                r = {"sim_train_n": len(tr), "sim_heldout_n": len(te), "sim_heldout_acc": boot(te[:, 0], pte == src["sec"][te[:, 0], te[:, 1]])}
                for g, (meta, mk, ticks, _) in real.items():
                    tg = mk["sec"][ticks[:, 0], ticks[:, 1]]
                    pred = (((f(real_n[g], ticks[:, 0], ticks[:, 1]) - mu) / sd) @ W + b).argmax(1).cpu().numpy()
                    maj = np.bincount(tg, minlength=9).argmax()
                    rr = {"n": len(tg), "acc": boot(ticks[:, 0], pred == tg), "majority": boot(ticks[:, 0], tg == maj), "acc_minus_majority": boot(ticks[:, 0], pred == tg, tg == maj),
                          "pred_hist": np.bincount(pred, minlength=9), "acc_vs_180_rotated_label": float((pred == np.array([(s + 4) % 8 for s in range(8)] + [8])[tg]).mean())}
                    if g == "sm64":
                        s_, t_ = ticks[:, 0], ticks[:, 1]
                        for nm, m in [(f"level{lv}", meta["t_level"][s_, t_] == lv) for lv in (6, 9, 16)] + [("cam_turning_gt10deg_5ticks", mk["turn5"][s_, t_] > 10), ("cam_still_le10deg", mk["turn5"][s_, t_] <= 10)]:
                            if m.sum():
                                rr[nm] = {"n": int(m.sum()), "acc": boot(s_[m], (pred == tg)[m]), "majority_in_subset": boot(s_[m], (tg == np.bincount(tg[m], minlength=9).argmax())[m])}
                    r[f"real_{g}"] = rr
                out[f"{sname}|{arm}|{subset}"] = r
                print(sname, arm, subset, json.dumps(r, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))[:600], flush=True)
    out["motion_coverage"] = motion_coverage(real, sm)
    jdump(OUT / "r0b.json", out)


def cam_frame(g, meta, s, t, k, signs=(1, 1)):
    if g == "sim":
        dx, dz = meta["x"][s, t + k] - meta["x"][s, t], meta["z"][s, t + k] - meta["z"][s, t]
        c = meta["cam_yaw"][s, t]
        return dx * np.cos(c) - dz * np.sin(c), dx * np.sin(c) + dz * np.cos(c)
    p = meta["t_pos"].astype(np.float64)
    if g == "sm64":
        c = meta["t_cam_yaw"][s, t].astype(np.float64) * 2 * np.pi / 65536
        dx, dz = p[s, t + k, 0] - p[s, t, 0], p[s, t + k, 2] - p[s, t, 2]
        return signs[0] * (dx * np.cos(c) - dz * np.sin(c)), signs[1] * (dx * np.sin(c) + dz * np.cos(c))
    c = np.radians(meta["t_angle"][s, t].astype(np.float64))
    dx, dy = p[s, t + k, 0] - p[s, t, 0], p[s, t + k, 1] - p[s, t, 1]
    return signs[0] * (dx * np.sin(c) - dy * np.cos(c)), signs[1] * (dx * np.cos(c) + dy * np.sin(c))


def align(g, meta, rows, pads, k, signs=(1, 1)):
    rt, fw = cam_frame(g, meta, rows[:, 0], rows[:, 1], k, signs)
    u = UNIT[pads[rows[:, 0], rows[:, 1], 0]]
    n = np.hypot(rt, fw) + 1e-9
    return (u[:, 0] * rt + u[:, 1] * fw) / n, n


def sm64_signs(meta, rows):
    best, bs = -9, (1, 1)
    for sg in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        v = align("sm64", meta, rows, meta["pad"], 5, sg)[0].mean()
        if v > best:
            best, bs = v, sg
    return bs, float(best)


def motion_coverage(real, sm):
    out = {}
    meta, mk, ticks, _ = real["sm64"]
    signs, best = sm64_signs(meta, ticks)
    out["sm64_camera_frame_signs_(right,fwd)_chosen_by_stick_alignment"] = {"signs": signs, "mean_cos_at_5": best,
                                                                              "note": "convention right = dx cos c - dz sin c, fwd = dx sin c + dz cos c with c = t_cam_yaw; signs flip each axis"}
    lv, cam = meta["t_level"], meta["t_cam_yaw"].astype(np.float64) * 360 / 65536
    okm = (lv[:, 1:] == lv[:, :-1]) & (lv[:, 1:] != 1)
    rate_sm = np.abs((cam[:, 1:] - cam[:, :-1] + 180) % 360 - 180)[okm]
    th = sm["is_third"].astype(bool) & sm["canon"]
    fp = ~sm["is_third"].astype(bool) & sm["canon"]
    cy = np.degrees(sm["cam_yaw"])
    rate = lambda m: np.abs((cy[m, 1:] - cy[m, :-1] + 180) % 360 - 180).ravel()
    dm, _, dt, _ = real["doom"][0], None, None, None
    ang = dm["t_angle"].astype(np.float64)
    okd = (dm["t_dead"][:, 1:] == 0) & (dm["t_dead"][:, :-1] == 0)
    rate_doom = np.abs((ang[:, 1:] - ang[:, :-1] + 180) % 360 - 180)[okd]
    q = lambda v: {"median": float(np.median(v)), "p90": float(np.percentile(v, 90)), "frac_gt5": float((v > 5).mean()), "frac_gt15": float((v > 15).mean()), "n": int(len(v))}
    out["camera_yaw_rate_deg_per_tick"] = {"sm64": q(rate_sm), "sim_third_person_canonical_camrel": q(rate(th)), "doom": q(rate_doom), "sim_first_person_canonical_tank": q(rate(fp))}
    rows_sim, _ = sim_rows(sm, 8, c=8)
    m = th[rows_sim[:, 0]]
    rs = rows_sim[m]
    al = {}
    for k in (1, 2, 3, 5, 8):
        a_sm, n_sm = align("sm64", meta, ticks, meta["pad"], k, signs)
        a_si, n_si = align("sim", sm, rs, sm["pad"], k)
        al[f"k{k}"] = {"sm64_mean_cos": float(a_sm.mean()), "sm64_frac_cos_gt_0.7": float((a_sm > 0.7).mean()),
                       "sim3rd_mean_cos": float(a_si.mean()), "sim3rd_frac_cos_gt_0.7": float((a_si > 0.7).mean())}
    out["stick_vs_displacement_alignment_after_switch"] = al
    t5_sm = mk["turn5"][ticks[:, 0], ticks[:, 1]]
    t5_si = np.degrees(np.abs((sm["cam_yaw"][rs[:, 0], rs[:, 1] + 5] - sm["cam_yaw"][rs[:, 0], rs[:, 1]] + np.pi) % (2 * np.pi) - np.pi))
    out["camera_turn_within_5_ticks_of_switch"] = {"sm64_frac_gt10deg": float((t5_sm > 10).mean()), "sm64_median_deg": float(np.median(t5_sm)),
                                                   "sim3rd_frac_gt10deg": float((t5_si > 10).mean()), "sim3rd_median_deg": float(np.median(t5_si))}
    sp = {}
    p = meta["t_pos"].astype(np.float64)
    for k in range(1, 9):
        v_sm = np.hypot(p[ticks[:, 0], ticks[:, 1] + k, 0] - p[ticks[:, 0], ticks[:, 1] + k - 1, 0], p[ticks[:, 0], ticks[:, 1] + k, 2] - p[ticks[:, 0], ticks[:, 1] + k - 1, 2])
        v_si = sm["dist_xz"][rs[:, 0], rs[:, 1] + k - 1]
        sp[f"tick{k}"] = {"sm64_speed_median_units": float(np.median(v_sm)), "sim3rd_speed_median_m": float(np.median(v_si))}
    out["speed_profile_after_switch"] = sp
    return out


# ---------------------------------------------------------------- sheets

def arrow(img, vec, color, scale=None, thick=2):
    h, w = img.shape[:2]
    v = np.asarray(vec, float)
    if scale is None:
        scale = 0.42 * w / max(np.hypot(*v), 1e-9)
    c = (w // 2, h // 2)
    cv2.arrowedLine(img, c, (int(c[0] + v[0] * scale), int(c[1] - v[1] * scale)), color, thick, tipLength=0.3)


def stick_vec(cell):
    ux, uy, r = stick_dir(int(cell))
    return ux * r / 2, uy * r / 2


def text(img, s, y, color=(255, 255, 255), sc=0.38):
    cv2.putText(img, s, (3, y), cv2.FONT_HERSHEY_SIMPLEX, sc, (0, 0, 0), 3)
    cv2.putText(img, s, (3, y), cv2.FONT_HERSHEY_SIMPLEX, sc, color, 1)


def tape_frames(g):
    cache = {}

    def get(b, t):
        if b not in cache:
            z = np.load(TAPES / g / f"body_{b:02d}.npz")
            cache[b] = (z["jpg"], z["off"])
        return decode_jpg(*cache[b], t)
    return get


def m1_sheet(path, d, g, meta, frames, pick_ok, H, rng, n=12, signs=(1, 1), title=""):
    rows = d["rows"]
    cand = np.nonzero(pick_ok)[0]
    if len(cand) == 0:
        return
    sel = rng.choice(cand, min(n, len(cand)), replace=False)
    tiles = []
    win = strict_win(d["scores"]["c64"][..., 1:2], d["valid"])[:, 0]
    for i in sel:
        s, t = rows[i]
        f0 = cv2.resize(frames(s, t), (220, 220))
        f8 = cv2.resize(frames(s, t + H), (220, 220))
        ex = d["cands"][i, 0, 0, 0]
        pk = d["pref"]["c64"][i, 1]
        arrow(f0, stick_vec(ex), (0, 255, 0), 80, 3)
        arrow(f0, stick_vec(d["cands"][i, pk, 0, 0]), (255, 0, 0), 60, 2)
        rt, fw = cam_frame(g, meta, np.array([s]), np.array([t]), H, signs)
        arrow(f8, (float(rt[0]), float(fw[0])), (0, 255, 255))
        text(f0, f"{g} {s}:{t} green=pressed red=W pick", 12)
        text(f0, f"motion win={int(win[i])} pick={['exec','rot180','rot90','rot270','mirror','other','other','other'][pk]}", 26)
        if g == "sim":
            text(f0, f"{'canon' if meta['canon'][s] else 'random'} {'3rd' if meta['is_third'][s] else '1st'} mode={'tank' if meta['ctrl_mode'][s] else 'camrel'} rot={np.degrees(meta['stick_rot'][s]):.0f} flip={int(meta['stick_flip'][s])}", 214, sc=0.34)
        text(f8, f"t+{H}: cyan = actual move in cam frame at t", 12)
        text(f8, f"(up = forward, right = right) |d|={float(np.hypot(rt[0], fw[0])):.2f}", 26)
        tiles.append(np.concatenate([f0, np.full((220, 4, 3), 255, np.uint8), f8], 1))
    while len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.concatenate([np.concatenate(tiles[k:k + 2], 1) for k in range(0, len(tiles), 2)], 0)
    hdr = np.full((24, grid.shape[1], 3), 30, np.uint8)
    text(hdr, title, 16, sc=0.5)
    cv2.imwrite(str(path), cv2.cvtColor(np.concatenate([hdr, grid], 0), cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 88])


def m2_sheet(path, store, frames, classes, rng, title, extra_name=None):
    tiles = []
    for cls, n, label in classes:
        pool_ = [(c, k) for c, pr in store.items() if cls in pr for k in range(len(pr[cls]["gap"]))]
        if not pool_:
            continue
        for j in rng.choice(len(pool_), min(n, len(pool_)), replace=False):
            c, k = pool_[j]
            e = store[c][cls]
            ti, tj = (int(e["ti"][k]), int(e["tj"][k])) if "ti" in e else (int(e["i"][k]), int(e["j"][k]))
            a, b = cv2.resize(frames(c, ti), (200, 200)), cv2.resize(frames(c, tj), (200, 200))
            tile = np.concatenate([a, np.full((200, 3, 3), 255, np.uint8), b], 1)
            text(tile, f"{label} | {c}: t{ti}/t{tj} gap {e['gap'][k] / 10:.1f}s", 12)
            dc = e["dcal"][k]
            s2 = f"dist {e['dist'][k]:.2f} dyaw {e['dyaw'][k]:.0f}  F d_cal {dc:.1f} ticks (raw {-e['sim']['F'][k]:.3f})"
            text(tile, s2, 26)
            if extra_name and extra_name in e["sim"]:
                text(tile, f"{extra_name} sim {e['sim'][extra_name][k]:.3f}", 40)
            tiles.append(tile)
    if not tiles:
        return
    while len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.concatenate([np.concatenate(tiles[k:k + 2], 1) for k in range(0, len(tiles), 2)], 0)
    hdr = np.full((24, grid.shape[1], 3), 30, np.uint8)
    text(hdr, title, 16, sc=0.5)
    cv2.imwrite(str(path), cv2.cvtColor(np.concatenate([hdr, grid], 0), cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 88])


# ---------------------------------------------------------------- commands

PREREG = {
    "M1": "Rows: SIM = fresh ticks where the newly drawn stick sector differs from the previous pad's and is not centre, t >= 63, t+8 < T (held-out worlds, sim's own bindings, no transform); "
          "REAL = T0 pre-registered primary switch ticks (grade.py real_masks, N=5). Score = the model's own counterfactual score 0.5 cos(dpred, dy) + 0.5 cos(pred, y) at k=H=8, "
          "strict win of the executed 8-tick pad sequence over every valid alternative (ties lose); alternatives = rot180, rot90, rot270, mirror of the executed sequence + 3 pad sequences "
          "from other ticks of the same world-episode/body (>= 16 ticks away; same stick ring, other sector when available; SM64 same level, Doom alive). Context arm cN = a fresh window "
          "of the last N ticks (real: truncated at the body's start); scr64 = 64-tick window with the context pads (prev at window ticks before t) permuted in time, prev at t kept. "
          "PRIMARY part = motion (amendment 9); layout reported beside it. SIM bar on run1's final checkpoint, random-binding worlds: acc(c64) >= 0.45, acc(c64)-acc(c1) >= 0.10, "
          "acc(c64)-acc(scr64) >= 0.10 (point estimates; CIs reported), and (a): W's L1 at k=8 below copy and below the zero-pad twin with paired CIs excluding 0 on moved ticks (motion part). "
          "REAL: per game acc(c64)-chance >= 0.15 with CI excluding 0, and acc(c64)-acc(scr64) CI excluding 0. Clusters: world-episode (sim), body (real).",
    "M2": "Place code F on still tokens (8x8) normalised per stream with the checkpoint's prior. Similarity = -d_sym (MRN, both directions averaged); calibrated ticks from the checkpoint's FIFO. "
          "SIM (held-out worlds, telemetry): same spot = avatar within 1.0 m; far = >= 5.0 m with view within 20 deg; AUC gap-stratified within world-episode, episode bootstrap. "
          "Camera test by turn size (0-30, 30-60, 60-90, >=90); the 0.75 bar on turns < 60 deg (addendum 4); >= 90 deg reported against the original bar as a diagnostic. "
          "Revisit = same spot, view within 20 deg, >= 100 ticks apart, went >= 5 m away in between, vs far same-view pairs >= 100 ticks apart: bar 0.85. Turn vs walk at k=8: "
          "stand-still turn (path < 0.15 m, turn >= 20 deg) vs walking (displacement >= 0.25 m/tick, turn < 10 deg): ratio of mean calibrated distances <= 0.25. Spearman(d_cal, geodesic) "
          "within 10 m >= 0.6 (per-episode, averaged). Consecutive still frames 8 ticks apart: median d_cal in [4, 16]. REAL: place_baseline.py pairs (load_meta/body_pairs) plus the same "
          "camera classes split by turn size; the trained code must beat the best frozen treatment (on the same pairs) with the paired body-bootstrap CI excluding 0, pair-weighted and body-mean, both games.",
}


def grade(ckpt, tag, dev, sheets=True, m1_only=False):
    d = OUT / tag
    d.mkdir(parents=True, exist_ok=True)
    if ckpt == "untrained":
        from couch.brain.core import Brain
        torch.manual_seed(0)
        ref = torch.load(sorted((CARD / "run1").glob("ckpt_*.pt"))[0], map_location="cpu", weights_only=False)
        brain = Brain(**ref["cfg"]).to(dev).eval()
        eye, ck = ref["eye"], {"cfg": ref["cfg"], "step": 0, "samples": 0, "ticks_seen": 0, "episodes_seen": 0, "note": "random init, seed 0; Eye prior from " + str(ref.get("data"))}
    else:
        brain, eye, ck = load_ckpt(ckpt, dev)
    H = brain.H
    info = {k: ck.get(k) for k in ("step", "samples", "minutes", "minutes_total", "ticks_seen", "episodes_seen", "sim", "bindings", "transform", "data", "lineage")}
    info.update({"ckpt": str(ckpt), "cfg": ck["cfg"], "cal_n": int(brain.cal_n)})
    t0 = time.time()
    m1, preds = m1_eval(brain, eye, dev, H)
    save_preds(d / "m1_preds.npz", preds)
    m1b = m1_bars(m1)
    jdump(d / "m1.json", {"info": info, "prereg": PREREG["M1"], "bars": m1b, "results": m1})
    print(f"[{tag}] M1 done {time.time() - t0:.0f}s {json.dumps(m1b)[:400]}", flush=True)
    if m1_only:
        return {"tag": tag, "info": info, "m1_bars": m1b}
    rng = np.random.default_rng(2)
    m2s, store_s, _ = m2_sim(brain, eye, dev, rng)
    m2r, store_r = m2_real(brain, eye, dev, rng)
    m2b = {"sim": m2_sim_bars(m2s), "real": m2_real_bars(m2r)}
    jdump(d / "m2.json", {"info": info, "prereg": PREREG["M2"], "bars": m2b, "sim": m2s, "real": m2r})
    flat = {}
    for ds, st in (("sim", store_s), *[(f"real_{g}", s) for g, s in store_r.items()]):
        for c, pr in st.items():
            for cls, v in pr.items():
                for key in ("i", "j", "gap", "dist", "dyaw", "dcal"):
                    if key in v:
                        flat[f"{ds}__{c}__{cls}__{key}"] = np.asarray(v[key])
                for nm, x in v["sim"].items():
                    flat[f"{ds}__{c}__{cls}__sim_{nm}"] = np.asarray(x)
    np.savez_compressed(d / "m2_pairs.npz", **flat)
    print(f"[{tag}] M2 done {time.time() - t0:.0f}s {json.dumps(m2b)[:600]}", flush=True)
    if sheets:
        draw_sheets(d, preds, store_s, store_r, H)
    return {"tag": tag, "info": info, "m1_bars": m1b, "m2_bars": m2b}


def draw_sheets(d, preds, store_s, store_r, H):
    rng = np.random.default_rng(3)
    sm = dict(np.load(OUT / "sim_meta.npz"))
    keep = list(sm["keep16"])
    simf = lambda s, t: sm["small"][keep.index(s), t]
    p = preds["sim"]
    ok = np.isin(p["rows"][:, 0], keep)
    m1_sheet(d / "m1_sheet_sim.jpg", p, "sim", sm, simf, ok, H, rng, 12, title="M1 sim held-out: green pressed stick, red W's pick (c64, motion), cyan = true move (telemetry)")
    for g in ("sm64", "doom"):
        meta = dict(np.load(OUT / f"real_{g}_meta.npz"))
        signs = sm64_signs(meta, preds[g]["rows"])[0] if g == "sm64" else (1, 1)
        m1_sheet(d / f"m1_sheet_{g}.jpg", preds[g], g, meta, tape_frames(g), np.ones(len(preds[g]["rows"]), bool), H, rng, 12, signs,
                 title=f"M1 {g} zero-shot: green pressed, red W pick, cyan true move in cam frame (signs {signs})")
    m2_sheet(d / "m2_sheet_sim.jpg", {s: v for s, v in store_s.items() if s in keep}, simf,
             (("turn_0_30", 2, "same spot turn<30"), ("turn_30_60", 2, "same spot turn 30-60"), ("turn_90_181", 2, "same spot turn>=90"), ("a_neg", 2, "far same view"), ("d_ret", 2, "revisit")),
             rng, "M2 sim held-out: pairs with F's calibrated distance", "frozen_std_tok8")
    for g, st in store_r.items():
        m2_sheet(d / f"m2_sheet_{g}.jpg", st, tape_frames(g),
                 (("turn_lt60", 2, "same spot turn<60"), ("a_pos", 2, "same spot turn>=90"), ("a_neg", 2, "far same view"), ("d_ret", 2, "revisit")),
                 rng, f"M2 {g} zero-shot: F calibrated distance; t0 std-tok8 frozen similarity", "t0_std-tok8")


def cmd_grade(a):
    dev = torch.device(a.device)
    torch.cuda.set_device(dev)
    r = grade(a.ckpt, a.tag, dev, sheets=not a.no_sheets, m1_only=a.m1_only)
    if a.m1_only:
        return
    with open(OUT / "curve.jsonl", "a") as f:
        f.write(json.dumps(r, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")


def cmd_watch(a):
    dev = torch.device(a.device)
    torch.cuda.set_device(dev)
    deadline = time.time() + 60 * a.minutes
    done = set()
    if (OUT / "curve.jsonl").exists():
        done = {json.loads(line)["tag"] for line in (OUT / "curve.jsonl").read_text().splitlines() if line.strip()}
    queue = []
    while time.time() < deadline and not (OUT / "STOP").exists():
        if "untrained" not in done and "untrained" not in queue and list((CARD / "run1").glob("ckpt_*.pt")):
            queue.insert(0, "untrained")
        for run in ("run1", "run2", "run3"):
            for p in sorted((CARD / run).glob("ckpt_*.pt"), key=lambda q: q.stat().st_mtime):
                tag = f"{run}_{p.stem}"
                if tag not in done and tag not in queue and time.time() - p.stat().st_mtime > 30:
                    queue.append(tag)
        if queue:
            tag = queue.pop(0)
            ck = "untrained" if tag == "untrained" else str(CARD / tag.split("_", 1)[0] / (tag.split("_", 1)[1] + ".pt"))
            try:
                r = grade(ck, tag, dev)
                with open(OUT / "curve.jsonl", "a") as f:
                    f.write(json.dumps(r, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")
            except Exception as e:
                import traceback
                traceback.print_exc()
                (OUT / f"FAILED_{tag}.txt").write_text(repr(e))
            done.add(tag)
            torch.cuda.empty_cache()
            continue
        pending = [p for r in ("run1", "run2", "run3") for p in (CARD / r).glob("ckpt_*.pt") if f"{r}_{p.stem}" not in done]
        if not pending and all((CARD / r / f"RUN{r[-1]}_DONE").exists() for r in ("run1", "run2", "run3")):
            break
        time.sleep(30)
    (OUT / "WATCH_DONE").write_text(time.strftime("%H:%M:%S"))


def cmd_curve(a):
    rows = []
    for d in sorted(OUT.iterdir()):
        if not (d / "m1.json").exists():
            continue
        m1 = json.loads((d / "m1.json").read_text())
        m2 = json.loads((d / "m2.json").read_text()) if (d / "m2.json").exists() else None
        i = m1["info"]
        r = {"tag": d.name, "run": d.name.split("_")[0], "minutes": i.get("minutes"), "step": i.get("step"), "samples": i.get("samples"),
             "ticks_seen": i.get("ticks_seen"), "episodes_seen": i.get("episodes_seen"), "bindings": i.get("bindings"), "transform": i.get("transform")}
        for sub in ("random_all", "canon_all", "random_noncanon_stick"):
            for part in ("motion", "layout"):
                e = m1["results"]["sim"][sub][part]
                r[f"sim_{sub}_{part}"] = {a: e[a]["acc"] for a in ("c1", "c4", "c8", "c16", "c32", "c64", "scr64", "stream")}
                r[f"sim_{sub}_{part}"]["c64_minus_c1"] = e["c64_minus_c1"]
                r[f"sim_{sub}_{part}"]["c64_minus_scr64"] = e["c64_minus_scr64"]
                r[f"sim_{sub}_{part}"]["kill_median"] = e["kill_rank64"]["median"]
                r[f"sim_{sub}_{part}"]["pred_W_copy_blind"] = [e["pred_l1_H"][k][0] for k in ("W_exec", "copy", "blind_zero_pads", "blind_mean_of_alts")]
            r[f"sim_{sub}_chance"] = m1["results"]["sim"][sub]["chance"]
        for g in ("sm64", "doom"):
            e = m1["results"][g]["prim"]["motion"]
            r[f"real_{g}_motion"] = {"c1": e["c1"]["acc"], "c64": e["c64"]["acc"], "scr64": e["scr64"]["acc"], "c64_minus_chance": e["c64"]["minus_chance"],
                                     "c64_minus_scr64": e["c64_minus_scr64"], "kill_median": e["kill_rank64"]["median"]}
            r[f"real_{g}_layout_c64"] = m1["results"][g]["prim"]["layout"]["c64"]["acc"]
        r["m1_bars"] = m1["bars"]
        if m2:
            r["m2_bars"] = m2["bars"]
        rows.append(r)
    jdump(OUT / "curve.json", rows)
    lines = []
    for r in rows:
        f = lambda v: "-" if v is None else f"{v:.3f}"
        sm, sc = r["sim_random_all_motion"], r["sim_canon_all_motion"]
        lines.append(f"{r['tag']:<22} min={r['minutes']} ticks={r['ticks_seen']} eps={r['episodes_seen']} | SIM rand motion c1 {f(sm['c1'][0])} c64 {f(sm['c64'][0])} scr {f(sm['scr64'][0])} "
                     f"| canon c1 {f(sc['c1'][0])} c64 {f(sc['c64'][0])} scr {f(sc['scr64'][0])} | REAL sm64 c64 {f(r['real_sm64_motion']['c64'][0])} scr {f(r['real_sm64_motion']['scr64'][0])} "
                     f"doom c64 {f(r['real_doom_motion']['c64'][0])} scr {f(r['real_doom_motion']['scr64'][0])}")
        if "m2_bars" in r:
            b = r["m2_bars"]["sim"]
            lines.append(f"{'':<22} M2 sim cam<60 {f(b['a_camera_turn_lt60_auc'])} cam>=90 {f(b['a_camera_turn_ge90_auc_diagnostic'])} revisit {f(b['revisit_auc'])} "
                         f"turn/walk {f((b['turn_walk_ratio_k8'] or [None])[0])} spearman {f(b['spearman_geodesic'])} consec8 {f(b['consec8_median_dcal'])}")
    (OUT / "curve.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


# ---------------------------------------------------------------- Proc3D v2 (B2 day 1): babble sheet, held-out worlds, M1/M2 grading, watcher

FN_LETTERS = "JI<>[]DP"  # jump interact cam_left cam_right strafe_left strafe_right dash pause (proc3d_world.FUNCS order)


def v2_enc_view(frames):
    x = F.interpolate(frames.permute(0, 3, 1, 2).float(), (256, 256), mode="bilinear", align_corners=False)
    return x.clamp(0, 255).round().byte().permute(0, 2, 3, 1)


def v2_world_text(env, w):
    from couch.sim.proc3d_world import ABILITIES, CAMS
    off = "".join(a[0] for a, c in zip(ABILITIES, env.can[w].tolist()) if not c)
    return (f"{CAMS[int(env.cam_kind[w])]} {'tank' if int(env.ctrl_mode[w]) else 'camrel'} rot{math.degrees(float(env.stick_rot[w])):.0f}"
            f"{' mir' if float(env.mirror[w]) < 0 else ''} lat{int(env.latency[w])} life{int(env.ep_len[w])} lives{int(env.lives[w])}{' off:' + off if off else ''}")


def v2_buttons(env, w, pad):
    inv = {int(b): FN_LETTERS[f] for f, b in enumerate(env.btn_fn[w].tolist()) if bool(env.fn_on[w, f])}
    return "".join(inv.get(j, "x") for j in range(pad.shape[-1] - 1) if int(pad[w, 1 + j]))


@torch.no_grad()
def cmd_babble2(a):
    from couch.sim import worlds
    dev = torch.device(a.device)
    torch.cuda.set_device(dev)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for b in ("canonical", "random"):
        sim = worlds.make(8, str(dev), a.seed, bindings=b, episodes=a.episodes)
        env, bab = sim.env, Babble(8, 9, 8.0, dev, a.seed + 1)
        frames, first = sim.reset()
        tiles, label = [[] for _ in range(8)], [v2_world_text(env, w) for w in range(8)]
        p0 = env.pos.clone()
        for t in range(64):
            pad, fresh = bab(first)
            if t % 8 == 0:
                img = v2_enc_view(frames).cpu().numpy()
                for w in range(8):
                    im = np.ascontiguousarray(img[w])
                    if bool(first[w]) and t > 0:
                        cv2.rectangle(im, (0, 0), (255, 255), (255, 0, 0), 6)
                        label[w] += f" | t{t}: " + v2_world_text(env, w)
                    arrow(im, stick_vec(int(pad[w, 0])), (0, 255, 0), 60, 3)
                    flags = " ".join(n for n, v in (("PAUSED", env.paused[w]), ("FADE", env.fade_t[w] > 0), ("BLK", env.blocked[w])) if bool(v))
                    text(im, f"t{t} s{int(pad[w, 0])} {v2_buttons(env, w, pad)}{' F' if bool(fresh[w]) else ''}", 14, sc=0.5)
                    text(im, f"{flags} d{float((env.pos[w] - p0[w]).norm()):.1f}m", 250, sc=0.5)
                    tiles[w].append(im)
            p0 = torch.where(first[:, None], env.pos, p0)
            frames, first = sim.step(pad)
        rows = []
        for w in range(8):
            hdr = np.full((22, 8 * 260, 3), 30, np.uint8)
            text(hdr, f"world {w}: {label[w]}", 16, sc=0.5)
            rows += [hdr, np.concatenate([np.pad(x, ((2, 2), (2, 2), (0, 0))) for x in tiles[w]], 1)]
        cv2.imwrite(str(out / f"sheet_babble_v2_{b}.jpg"), cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    n, T = a.worlds, a.ticks
    sim = worlds.make(n, str(dev), a.seed + 7, bindings="family", episodes=a.episodes, hw=32)
    env, bab = sim.env, Babble(n, 9, 8.0, dev, a.seed + 8)
    frames, first = sim.reset()
    rec = {k: np.zeros((n, T), np.float32) for k in ("paused", "fade", "ctl", "moved", "blocked", "first", "life", "pit", "toggle", "death", "fall")}
    for t in range(T):
        pos, yaw, cam, paused, fade = env.pos.clone(), env.yaw.clone(), env.cam_yaw.clone(), env.paused.clone(), env.fade_t.clone()
        life = env.ep_len.clone()
        pad, _ = bab(first)
        rec["first"][:, t] = first.cpu().numpy()
        frames, first = sim.step(pad)
        tl = env.telem()
        ang = lambda x, y: torch.rad2deg((x - y + math.pi) % (2 * math.pi) - math.pi).abs()
        mv = ((env.pos[:, ::2] - pos[:, ::2]).norm(dim=-1) > 0.02) | (ang(env.yaw, yaw) > 0.5) | (ang(env.cam_yaw, cam) > 0.5)
        for k, v in (("paused", paused), ("fade", fade > 0), ("ctl", ~paused & (fade == 0)), ("moved", ~paused & (fade == 0) & mv & ~first),
                     ("blocked", tl["blocked"]), ("life", life), ("pit", pos[:, 1] < -0.1), ("toggle", tl["events"]["pause"]),
                     ("death", tl["events"]["death"]), ("fall", tl["events"]["fall"])):
            rec[k][:, t] = v.float().cpu().numpy()
    lives = []
    for w in range(n):
        st = list(np.nonzero(rec["first"][w])[0]) + [T]
        for s0, s1 in zip(st[:-1], st[1:]):
            if s1 == T and s1 - s0 < rec["life"][w, s0]:
                continue
            lives.append({k: float(rec[k][w, s0:s1].mean()) for k in ("paused", "fade", "ctl", "moved", "blocked", "pit")} |
                         {"len": int(s1 - s0), "designed": int(rec["life"][w, s0]), "toggles": int(rec["toggle"][w, s0:s1].sum()),
                          "deaths": int(rec["death"][w, s0:s1].sum()), "falls": int(rec["fall"][w, s0:s1].sum())})
    res = {"worlds": n, "ticks": T, "bindings": "family", "episodes": a.episodes, "complete_lives": len(lives),
           "definition": "per tick, telemetry (evaluation only): paused; fade (death/fall fade-out); ctl = not paused and not fading; moved = ctl and the avatar moved > 2 cm "
                         "in xz or its yaw or the camera yaw turned > 0.5 deg between this frame and the next; blocked = the sim's own flag; pit = avatar below the floor"}
    for name, sel in (("all_lives", lambda r: True), ("short_48_96", lambda r: r["designed"] <= 96), ("long_256_640", lambda r: r["designed"] >= 256)):
        L = [r for r in lives if sel(r)]
        if not L:
            continue
        wt = np.array([r["len"] for r in L], float)
        res[name] = {"lives": len(L), "ticks": int(wt.sum()), **{f"tick_share_{k}": float(np.average([r[k] for r in L], weights=wt)) for k in ("paused", "fade", "ctl", "moved", "blocked", "pit")},
                     "lives_with_moved_below_half": float(np.mean([r["moved"] < 0.5 for r in L])), "lives_paused_over_half": float(np.mean([r["paused"] > 0.5 for r in L])),
                     "pause_toggles_per_100_ticks": float(100 * sum(r["toggles"] for r in L) / wt.sum()), "deaths_per_life": float(np.mean([r["deaths"] for r in L])),
                     "falls_per_life": float(np.mean([r["falls"] for r in L])), "ended_before_designed": float(np.mean([r["len"] < r["designed"] for r in L]))}
    jdump(out / "babble_v2_stats.json", res)
    print(json.dumps(res, indent=1), flush=True)


V2_CLASSES = ("canonical", "random", "diagonal")


@torch.no_grad()
def encode_v2(dev, model, out, cls, seed, n, T, n_small, still_every=4, nb=9):
    from couch.sim import worlds
    sim = worlds.make(n, str(dev), seed, bindings=cls, episodes=f"1:{T + 1}-{T + 1}")
    env = sim.env
    eye = Eye(dev, n_streams=n, graph=False, chunk=32, model=model)
    mm = {k: np.lib.format.open_memmap(out / f"{cls}_{k}.npy", "w+", np.float32, shp) for k, shp in
          (("X", (n, T, 64, 256)), ("D", (n, T, 16, 256)), ("S", (n, T // still_every, 64, 256)))}
    bab = Babble(n, nb, 8.0, dev, seed + 1)
    rec = {k: np.zeros((n, T) + s, np.float32) for k, s in (("pos", (3,)), ("yaw", ()), ("cam_yaw", ()), ("paused", ()), ("fade", ()), ("blocked", ()))}
    pads, prev, fresh, first_ = (np.zeros((n, T, 1 + nb), np.int16), np.zeros((n, T, 1 + nb), np.int16), np.zeros((n, T), bool), np.zeros((n, T), bool))
    small = np.zeros((min(n_small, n), T, 96, 128, 3), np.uint8)
    seg_w = []
    neutral = torch.zeros(n, 1 + nb, dtype=torch.long, device=dev)
    neutral[:, 0] = NEUTRAL
    frames, first = sim.reset()
    last = neutral.clone()
    seg = np.zeros((n, T), np.int64)
    nseg = np.arange(n)
    t0 = time.time()
    for t in range(T):
        if bool(first.any()):
            eye.refill |= first
            tw = env.telem()["world"]
            for w in first.nonzero().squeeze(1).tolist():
                if t > 0:
                    nseg[w] = n + len(seg_w)
                seg_w.append({"stream": int(nseg[w]), "t0": t, **{k: tw[k][w].cpu().numpy() for k in ("stick_rot", "mirror", "ctrl_mode", "cam_kind", "can", "latency",
                                                                                                    "box_lo", "box_hi", "box_on", "arena", "lives", "seed_w")}})
        seg[:, t] = nseg
        X, D, _ = raw_clip(eye, frames)
        mm["X"][:, t], mm["D"][:, t] = X.cpu().numpy(), D.cpu().numpy()
        if t % still_every == 0:
            mm["S"][:, t // still_every] = raw_still(eye, frames)[0].cpu().numpy()
        small[:, t] = F.interpolate(frames[:len(small)].permute(0, 3, 1, 2).float(), (96, 128), mode="area").round().byte().permute(0, 2, 3, 1).cpu().numpy()
        tl = env.telem()
        for k in ("pos", "yaw", "cam_yaw", "paused", "fade", "blocked"):
            rec[k][:, t] = tl[k].float().cpu().numpy()
        pad, fr = bab(first)
        pv = torch.where(first[:, None], neutral, last)
        pads[:, t], prev[:, t], fresh[:, t], first_[:, t] = pad.cpu().numpy(), pv.cpu().numpy(), fr.cpu().numpy(), first.cpu().numpy()
        frames, first = sim.step(pad)
        last = pad
        if t % 64 == 0:
            print(f"[enc2 {cls}] {t}/{T} {time.time() - t0:.0f}s", flush=True)
    for v in mm.values():
        v.flush()
    segs = {k: np.stack([s[k] for s in seg_w]) for k in seg_w[0]}
    np.savez(out / f"{cls}_meta.npz", pad=pads, prev=prev, fresh=fresh, first=first_, seg=seg, small=small, still_every=still_every,
             **rec, **{f"seg_{k}": v for k, v in segs.items()})
    print(f"[enc2 {cls}] done {time.time() - t0:.0f}s segments {len(seg_w)}", flush=True)


def cmd_encode2(a):
    dev = torch.device(a.device)
    torch.cuda.set_device(dev)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    from transformers import VJEPA2Model
    from couch.brain.perception import NAME
    model = VJEPA2Model.from_pretrained(NAME, dtype=torch.float32, attn_implementation="sdpa").to(dev, torch.bfloat16).eval().requires_grad_(False)
    for k, cls in enumerate(V2_CLASSES):
        encode_v2(dev, model, out, cls, a.seed + 100 * k, a.worlds, a.ticks, a.n_small)
    (out / "ENC2_DONE").write_text(time.strftime("%H:%M:%S"))


# corrected M1 for v2 status lines (orchestrator 2026-12-01 15:45): distinct-candidate chance, a dedicated rng for the "other"
# alternatives, the hold-preserving time-shift arm, the mean of W's predictions over the alternatives as the blind control

def make_alts2(pads, rows, H, seed, group=None, far=16, n_other=3):
    rng = np.random.default_rng(seed)
    maps = cellmaps()
    N, Tn = len(rows), pads.shape[1]
    s, t = rows[:, 0], rows[:, 1]
    ex = pads[s[:, None], t[:, None] + np.arange(H)].astype(np.int64)
    out = np.repeat(ex[:, None], 5 + n_other, 1)
    for k, m in enumerate(maps.values()):
        out[:, k + 1, :, 0] = m[ex[..., 0]]
    matched = np.zeros(N, bool)
    cand = np.arange(Tn - H + 1)
    for i in range(N):
        ok = np.abs(cand - t[i]) >= far
        if group is not None:
            ok &= (group[s[i], cand] == group[s[i], t[i]]) & (group[s[i], cand + H - 1] == group[s[i], t[i]])
        c0 = pads[s[i], cand, 0]
        pref = ok & (RING[c0] == RING[ex[i, 0, 0]]) & (SECTOR[c0] != SECTOR[ex[i, 0, 0]])
        have, got = [out[i, k] for k in range(5)], 0
        for q, pool_ in enumerate((np.nonzero(pref)[0], np.nonzero(ok & ~pref)[0])):
            for j in rng.permutation(pool_):
                if got == n_other:
                    break
                w = pads[s[i], cand[j] + np.arange(H)].astype(np.int64)
                if not any(identical(w, h).all() for h in have):
                    out[i, 5 + got] = w
                    have.append(w)
                    got += 1
            if q == 0:
                matched[i] = got == n_other
    valid = np.ones(out.shape[:2], bool)
    for k in range(1, out.shape[1]):
        valid[:, k] = ~np.stack([identical(out[:, k], out[:, j]).all(-1) for j in range(k)], 1).any(1)
    return out, valid, matched


@torch.no_grad()
def window_states2(brain, Xn, Dn, prev, rows, c, mode, rng):
    dev, hs, ss, ms, vs = Xn.device, [], [], [], []
    bs = int(max(8, min(256, 1536 // c)))
    ar = np.arange(c)
    for i in range(0, len(rows), bs):
        r = rows[i:i + bs]
        idx = r[:, 1:2] - c + 1 + ar[None]
        valid = idx >= 0
        idc = np.maximum(idx, 0)
        pw = prev[r[:, :1], idc].astype(np.int64)
        for j in range(len(r)) if mode != "plain" else ():
            v = np.nonzero(valid[j, :-1])[0]
            if mode == "scramble":
                pw[j, v] = pw[j, rng.permutation(v)]
            elif len(v) >= 33:
                pw[j, v] = pw[j, np.roll(v, int(rng.integers(16, len(v) - 16)))]
        S_, I_ = torch.as_tensor(r[:, :1], device=dev), torch.as_tensor(idc, device=dev)
        st = torch.as_tensor(np.where(valid, 0, -1), device=dev)
        o = brain(Xn[S_, I_].float(), Dn[S_, I_].float(), torch.as_tensor(pw, device=dev), st, mem=brain.w_mem is not None)
        hs.append(o[0][:, -1])
        ss.append(o[1][:, -1])
        if brain.w_mem is not None:
            m, v = brain.window(o[2], st, torch.arange(len(r), device=dev), torch.full((len(r),), c - 1, device=dev))
            ms.append(m.half())
            vs.append(v)
    return torch.cat(hs), torch.cat(ss), ((torch.cat(ms), torch.cat(vs)) if ms else None)


def m1_dataset2(brain, Xn, Dn, pads, prev, rows, cl, H, seed, group=None, arms=("c64", "c1", "scr64", "shift64")):
    s, t = rows[:, 0], rows[:, 1]
    dev = Xn.device
    S_, T_ = torch.as_tensor(s, device=dev), torch.as_tensor(t, device=dev)
    y0 = brain.targets(Xn[S_, T_].float(), Dn[S_, T_].float())
    yH = brain.targets(Xn[S_, T_ + H].float(), Dn[S_, T_ + H].float())
    cands, valid, matched = make_alts2(pads, rows, H, seed, group)
    res = {}
    for k, name in enumerate(arms):
        mode = "scramble" if name.startswith("scr") else "shift" if name.startswith("shift") else "plain"
        c = int("".join(ch for ch in name if ch.isdigit()))
        h, sl, mem = window_states2(brain, Xn, Dn, prev, rows, c, mode, np.random.default_rng(seed + 10 + k))
        sc, l1, lmean = predict_k(brain, h, sl, y0, yH, cands, valid, mem)
        res[name] = sc
        if name == arms[0]:
            l1x, lm = l1[:, 0], lmean
    copy = np.stack([(y0[q] - yH[q]).float().abs().mean((-2, -1)).cpu().numpy() for q in range(2)], 1)
    pref = {name: np.where(valid[..., None], sc, -np.inf).argmax(1) for name, sc in res.items()}
    return {"rows": rows, "cl": cl, "cands": cands, "valid": valid, "matched": matched, "scores": res, "pref": pref, "l1_exec": l1x, "l1_meanalt": lm,
            "l1_copy": copy}


def m1_summary2(d, subsets, full="c64"):
    out = {}
    chance = 1.0 / d["valid"].sum(1)
    for sub, m in subsets.items():
        if m.sum() == 0:
            out[sub] = {"n": 0}
            continue
        cl = d["cl"][m]
        r = {"n": int(m.sum()), "clusters": int(len(np.unique(cl))), "chance_distinct": float(chance[m].mean()),
             "alts_ring_matched_frac": float(d["matched"][m].mean())}
        for q, part in enumerate(("layout", "motion")):
            w = {a: strict_win(sc[m][..., q:q + 1], d["valid"][m])[:, 0] for a, sc in d["scores"].items()}
            pr = {a: {"acc": boot(cl, w[a]), "minus_chance": boot(cl, w[a], chance[m])} for a in w}
            for a in w:
                if a != full:
                    pr[f"{full}_minus_{a}"] = boot(cl, w[full], w[a])
            ex, cp, ma = d["l1_exec"][m, q], d["l1_copy"][m, q], d["l1_meanalt"][m, q]
            pr["pred_l1_H"] = {"W_exec": boot(cl, ex), "copy": boot(cl, cp), "blind_mean_of_alts": boot(cl, ma), "W_minus_copy": boot(cl, ex, cp),
                               "W_minus_blind_mean_of_alts": boot(cl, ex, ma)}
            r[part] = pr
        out[sub] = r
    return out


def full_window_rows(fresh, pad, prev, seg, H, c=64):
    sec, psec = SECTOR[pad[..., 0]], SECTOR[prev[..., 0]]
    S, T = sec.shape
    ok = fresh & (sec != psec) & (sec != 8)
    ok[:, :c - 1] = False
    ok[:, T - H:] = False
    ok[:, c - 1:T - H] &= (seg[:, :T - H - c + 1] == seg[:, c - 1:T - H]) & (seg[:, c - 1:T - H] == seg[:, c - 1 + H:])
    return np.argwhere(ok)


def v2_sim_m1(brain, eye, dev, H, enc, seed=11, classes=V2_CLASSES):
    n0 = float(eye.get("n0", 1.0))
    out, preds = {}, {}
    for cls in classes:
        sm = dict(np.load(enc / f"{cls}_meta.npz"))
        Xn = normed(np.load(enc / f"{cls}_X.npy", mmap_mode="r"), eye["prior"]["x"], n0, dev, first=sm["first"])
        Dn = normed(np.load(enc / f"{cls}_D.npy", mmap_mode="r"), eye["prior"]["d"], n0, dev, first=sm["first"])
        rows = full_window_rows(sm["fresh"], sm["pad"].astype(np.int64), sm["prev"].astype(np.int64), sm["seg"], H)
        s, t = rows[:, 0], rows[:, 1]
        d = m1_dataset2(brain, Xn, Dn, sm["pad"].astype(np.int64), sm["prev"].astype(np.int64), rows, sm["seg"][s, t], H, seed, sm["seg"])
        key = {int(k): i for i, k in enumerate(sm["seg_stream"])}
        si = np.array([key[int(x)] for x in sm["seg"][s, t]])
        live = (sm["paused"][s, t] == 0) & (sm["paused"][s, t + H] == 0) & (sm["fade"][s, t] == 0) & (sm["fade"][s, t + H] == 0)
        path = np.linalg.norm(np.diff(sm["pos"][..., ::2], axis=1), axis=-1)
        cs = np.concatenate([np.zeros((path.shape[0], 1)), np.cumsum(path, 1)], 1)
        dyaw = np.degrees(np.abs((sm["cam_yaw"][s, t + H] - sm["cam_yaw"][s, t] + np.pi) % (2 * np.pi) - np.pi))
        moved = (cs[s, t + H] - cs[s, t] > 0.5) | (dyaw > 10)
        tank = sm["seg_ctrl_mode"][si] == 1
        out[cls] = m1_summary2(d, {"all": np.ones(len(rows), bool), "live": live, "moved": moved, "tank": tank, "camrel": ~tank,
                                   "first_person": sm["seg_cam_kind"][si] == 0, "third_person": sm["seg_cam_kind"][si] > 0})
        preds[cls] = d
        del Xn, Dn
        torch.cuda.empty_cache()
    return out, preds


def v2_real_m1(brain, eye, dev, H, seed=12):
    n0 = float(eye.get("n0", 1.0))
    out = {}
    for g in ("sm64", "doom"):
        meta = dict(np.load(OUT / f"real_{g}_meta.npz"))
        pad = meta["pad"].astype(np.int64)
        Xn = normed(np.load(OUT / f"real_{g}_X.npy", mmap_mode="r"), eye["prior"]["x"], n0, dev)
        Dn = normed(np.load(OUT / f"real_{g}_D.npy", mmap_mode="r"), eye["prior"]["d"], n0, dev)
        mk = real_masks(meta, g, 5)
        rows = np.argwhere(mk["prim"])
        group = meta["t_level"].astype(np.int64) if g == "sm64" else (meta["t_dead"] == 0).astype(np.int64)
        d = m1_dataset2(brain, Xn, Dn, pad, real_prev(pad), rows, rows[:, 0], H, seed, group)
        out[g] = m1_summary2(d, {"prim": np.ones(len(rows), bool)})
        del Xn, Dn
        torch.cuda.empty_cache()
    return out


def stored_sets(card, train_shards=("a0_000000", "a0_000001")):
    from couch.sim import worlds
    D = Path(card) / "data"
    sets = {}
    for name, d, shard_names in (("train", D / "main", train_shards), *[(f"heldout_{c}", D / f"heldout_{c}", None) for c in ("canon", "random", "diagonal")]):
        names = list(shard_names) if shard_names else sorted(p.name[:-3] for p in d.glob("*.ok"))
        if not names or not all((d / f"{nm}.ok").exists() for nm in names):
            continue
        sets[name] = {k: np.concatenate([np.load(d / f"{nm}_{k}.npy", mmap_mode="r") for nm in names], 0) for k in ("X", "D", "pad", "prev", "fresh", "first", "stream")}
    if "train" in sets:
        meta = json.loads(next((D / "main").glob("actor0_*.json")).read_text())
        w = worlds.Worlds(meta["worlds"], "cpu", meta["seed"], meta["bindings"], meta["episodes"], 8, meta["n_buttons"])
        first = np.concatenate([np.load(D / "main" / f"{nm}_first.npy") for nm in train_shards], 1)
        stream = np.concatenate([np.load(D / "main" / f"{nm}_stream.npy") for nm in train_shards], 1)
        kind = {}
        for t in range(first.shape[1]):
            for wi in np.nonzero(first[:, t])[0]:
                p = w.sample(torch.tensor([int(wi)]))[0][0]
                rot, mir = float(p[22]) * 360 - 180, float(p[23]) >= 0.5
                kind[int(stream[wi, t])] = "canon" if abs(rot) < 1e-3 and not mir else "quarter" if abs(rot / 90 - round(rot / 90)) < 1e-4 else "uniform"
        sets["train"]["kind"] = kind
    return sets


def v2_stored_m1(brain, dev, H, card, seed=13):
    out = {}
    for name, st in stored_sets(card).items():
        Xn = torch.as_tensor(np.asarray(st["X"]), device=dev)
        Dn = torch.as_tensor(np.asarray(st["D"]), device=dev)
        pad, prev = st["pad"].astype(np.int64), st["prev"].astype(np.int64)
        rows = full_window_rows(st["fresh"], pad, prev, st["stream"], H)
        if len(rows) == 0:
            continue
        cl = st["stream"][rows[:, 0], rows[:, 1]]
        d = m1_dataset2(brain, Xn, Dn, pad, prev, rows, cl, H, seed, st["stream"], arms=("c64",))
        subs = {"all": np.ones(len(rows), bool)}
        if "kind" in st:
            for k in ("canon", "quarter", "uniform"):
                subs[k] = np.array([st["kind"].get(int(c)) == k for c in cl])
        out[name] = m1_summary2(d, subs)
        del Xn, Dn
        torch.cuda.empty_cache()
    return out


def pair_classes2(P, yaw, T, close, far, rng, stride, K=3000):
    # pair_classes on stills taken every `stride` ticks: gaps in ticks
    iu, ju = np.triu_indices(T, 1)
    E = np.linalg.norm(P[iu] - P[ju], axis=1)
    A = np.abs((yaw[iu] - yaw[ju] + 180) % 360 - 180)
    G = (ju - iu) * stride
    cl, fr, sv = E < close, E >= far, A <= 20
    rev = cl & sv & (G >= 100)
    ex = np.zeros(len(G))
    w = np.nonzero(rev)[0]
    for u in np.unique(iu[w]):
        run = np.maximum.accumulate(np.linalg.norm(P[u:] - P[u], axis=1))
        m = w[iu[w] == u]
        ex[m] = run[ju[m] - u]
    cls = {f"turn_{lo}_{hi}": cl & (A >= lo) & (A < hi) for lo, hi in TURN_BINS}
    cls.update({"turn_lt60": cl & (A < 60), "a_neg": fr & sv, "f_same": cl & sv, "d_ret": rev & (ex >= far), "d_stay": rev & (ex < far), "d_neg": fr & sv & (G >= 100)})
    out = {}
    for k, m in cls.items():
        w = np.nonzero(m)[0]
        if len(w) > K:
            w = np.sort(rng.choice(w, K, replace=False))
        out[k] = dict(i=iu[w], j=ju[w], gap=G[w], dist=E[w], dyaw=A[w])
    return out


def v2_m2_sim(brain, eye, dev, enc, rng):
    n0 = float(eye.get("n0", 1.0))
    res = {}
    for cls in V2_CLASSES:
        sm = dict(np.load(enc / f"{cls}_meta.npz"))
        k = int(sm["still_every"])
        tk = np.arange(0, sm["seg"].shape[1], k)
        first = sm["first"][:, tk] | np.concatenate([np.zeros((sm["seg"].shape[0], 1), bool), sm["seg"][:, tk[1:]] != sm["seg"][:, tk[:-1]]], 1)
        Sn = normed(np.load(enc / f"{cls}_S.npy", mmap_mode="r"), eye["prior"]["s"], n0, dev, first=first)
        z = place_codes(brain, Sn)
        del Sn
        store, tw, sp, cc = {}, [], [], []
        for s in range(z.shape[0]):
            seg = sm["seg"][s, tk]
            for sid in np.unique(seg):
                ii = np.nonzero(seg == sid)[0]
                if len(ii) < 10:
                    continue
                d = dsym(brain, z[s, torch.as_tensor(ii, device=dev)]).cpu().numpy()
                dc = calib(brain, d)
                P = sm["pos"][s, tk[ii]][:, ::2].astype(np.float64)
                yaw = np.degrees(sm["cam_yaw"][s, tk[ii]]).astype(np.float64)
                pr = pair_classes2(P, yaw, len(ii), 1.0, 5.0, rng, k)
                for v in pr.values():
                    v["sim"] = {"F": -d[v["i"], v["j"]]}
                    v["dcal"] = dc[v["i"], v["j"]]
                store[int(sid)] = pr
                path = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(sm["pos"][s, :, ::2], axis=0), axis=-1))][tk[ii]]
                j = np.arange(len(ii) - 2)
                pk, ek = path[j + 2] - path[j], np.linalg.norm(P[j + 2] - P[j], axis=1)
                ak = np.abs((yaw[j + 2] - yaw[j] + 180) % 360 - 180)
                tw.append((int(sid), d[j, j + 2], (pk < 0.15) & (ak >= 20), (ek >= 0.25 * 2 * k) & (ak < 10)))
                cc.append(dc[j, j + 2])
                iu, ju = np.triu_indices(len(ii), 1)
                E = np.linalg.norm(P[iu] - P[ju], axis=1)
                w = np.nonzero(E <= 10.0)[0]
                rho = spearman(d[iu[w], ju[w]], E[w]) if len(w) >= 10 else float("nan")
                if np.isfinite(rho):
                    sp.append((int(sid), rho))
        U = units_for(store, SIM_TESTS, ["F"])
        r = {t: cluster_auc(u, ["F"]) for t, u in U.items()}
        cl = np.concatenate([np.full(len(e[1]), e[0]) for e in tw])
        dr, tu, wa = (np.concatenate([e[i] for e in tw]) for i in (1, 2, 3))
        r["turn_vs_walk_k8_raw_ratio"] = boot_ratio(cl, dr, tu, dr, wa) if tu.any() and wa.any() else None
        r["turn_vs_walk_counts"] = [int(tu.sum()), int(wa.sum())]
        r["spearman_euclid_le10m"] = boot(np.array([e[0] for e in sp]), np.array([e[1] for e in sp])) if sp else None
        v = np.concatenate(cc) if cc else np.array([np.nan])
        r["consec8_median_dcal"] = float(np.nanmedian(v)) if np.isfinite(v).any() else None
        res[cls] = r
    return res


def v2_status(tag, ck, m1s, m1r, st, m2s, m2r, ref, learn_log):
    a = lambda e: None if e is None else [round(x, 4) if x is not None else None for x in e]
    line = {"tag": tag, "minutes": ck.get("minutes"), "minutes_total": ck.get("minutes_total"), "step": ck.get("step"), "ticks_seen": ck.get("ticks_seen"),
            "lives_seen": ck.get("episodes_seen")}
    line["train_vs_heldout_c64_motion"] = {f"{n}{'' if s == 'all' else '_' + s}": {"acc": a(r[s]["motion"]["c64"]["acc"]), "chance": round(r[s]["chance_distinct"], 4), "n": r[s]["n"]}
                                          for n, r in st.items() for s in r if r[s].get("n")}
    line["m1_v2"] = {}
    for cls, r in m1s.items():
        e = r["all"]["motion"]
        line["m1_v2"][cls] = {"c64": a(e["c64"]["acc"]), "c1": a(e["c1"]["acc"]), "scr64": a(e["scr64"]["acc"]), "shift64": a(e["shift64"]["acc"]),
                              "chance": round(r["all"]["chance_distinct"], 4), "n": r["all"]["n"], "worlds": r["all"]["clusters"],
                              "c64_minus_scr64": a(e["c64_minus_scr64"]), "c64_minus_shift64": a(e["c64_minus_shift64"]),
                              "W_minus_copy": a(e["pred_l1_H"]["W_minus_copy"]), "W_minus_blind_meanalt": a(e["pred_l1_H"]["W_minus_blind_mean_of_alts"]),
                              "live_c64": a(r["live"]["motion"]["c64"]["acc"]) if r["live"].get("n") else None, "live_n": r["live"]["n"]}
    line["m1_real"] = {}
    for g, r in m1r.items():
        e = r["prim"]["motion"]
        line["m1_real"][g] = {"c64": a(e["c64"]["acc"]), "scr64": a(e["scr64"]["acc"]), "shift64": a(e["shift64"]["acc"]), "chance": round(r["prim"]["chance_distinct"], 4),
                              "n": r["prim"]["n"], "c64_minus_scr64": a(e["c64_minus_scr64"]), "c64_minus_shift64": a(e["c64_minus_shift64"]),
                              "canon_only_ref_run2_c64": a(ref[g]["prim"]["motion"]["c64"]["acc"]) if ref else None}
    g = lambda r, t: ((r.get(t) or {}).get("F") or {}).get("auc", [None])[0]
    line["m2_sim"] = {cls: {"cam_ge90": g(r, "cam_turn_90_181"), "cam_0_30": g(r, "cam_turn_0_30"), "cam_30_60": g(r, "cam_turn_30_60"), "cam_60_90": g(r, "cam_turn_60_90"),
                            "revisit": g(r, "revisit_returned"), "turn_walk_raw": (r["turn_vs_walk_k8_raw_ratio"] or [None])[0],
                            "spearman_euclid": (r["spearman_euclid_le10m"] or [None])[0], "consec8_dcal": r["consec8_median_dcal"]} for cls, r in m2s.items()}
    line["m2_real"] = {gm: {t: {"F": (b.get(t) or {}).get("F_auc", [None])[0], "best_frozen": (b.get(t) or {}).get("best_frozen_auc", [None])[0]}
                            for t in ("cam_turn_90_181", "cam_turn_lt60")} for gm, b in m2r.items() if isinstance(b, dict)}
    if learn_log:
        f = lambda k: (learn_log.get(k) or {}).get("cf_acc_motion_H_fresh")
        line["learner_log"] = {"minutes": learn_log.get("minutes"), "train_worlds_fresh": f("eval_train_worlds"), "heldout_canon_fresh": f("eval_heldout_canon"),
                               "heldout_random_fresh": f("eval_heldout_random"), "train_batch_total": (learn_log.get("train_batch") or {}).get("total")}
    return line


def grade2(ckpt, tag, dev, card, sheets=True):
    card = Path(card)
    enc, d = card / "milestones", card / "milestones" / tag
    d.mkdir(parents=True, exist_ok=True)
    brain, eye, ck = load_ckpt(ckpt, dev)
    H, t0 = brain.H, time.time()
    info = {k: ck.get(k) for k in ("step", "samples", "minutes", "minutes_total", "ticks_seen", "episodes_seen", "sim", "bindings", "transform", "data", "lineage")}
    m1s, preds = v2_sim_m1(brain, eye, dev, H, enc)
    m1r = v2_real_m1(brain, eye, dev, H)
    st = v2_stored_m1(brain, dev, H, card) if ck.get("sim") == "proc3d-v2" else {}
    print(f"[{tag}] M1 done {time.time() - t0:.0f}s", flush=True)
    rng = np.random.default_rng(2)
    m2s = v2_m2_sim(brain, eye, dev, enc, rng)
    m2r, _ = m2_real(brain, eye, dev, rng)
    m2rb = m2_real_bars(m2r)
    print(f"[{tag}] M2 done {time.time() - t0:.0f}s", flush=True)
    jdump(d / "grade2.json", {"info": info, "m1_v2_sim": m1s, "m1_real": m1r, "train_vs_heldout_stored": st, "m2_v2_sim": m2s, "m2_real_bars": m2rb,
                              "note": "corrected M1 (orchestrator 15:45): chance = mean 1/distinct valid candidates; 'other' alternatives from a dedicated rng; "
                                      "shift64 = context pads rolled 16-47 ticks with the pad at t kept; blind = mean of W's predictions over the valid alternatives"})
    save_preds(d / "m1_v2_preds.npz", preds)
    if sheets:
        sm = dict(np.load(enc / "canonical_meta.npz"))
        p = preds["canonical"]
        n = len(sm["pos"])
        meta = {"x": sm["pos"][..., 0], "z": sm["pos"][..., 2], "cam_yaw": sm["cam_yaw"], "canon": np.ones(n, bool), "is_third": sm["seg_cam_kind"][:n] > 0,
                "ctrl_mode": sm["seg_ctrl_mode"][:n], "stick_rot": sm["seg_stick_rot"][:n], "stick_flip": sm["seg_mirror"][:n]}
        ns = len(sm["small"])
        m1_sheet(d / "m1_sheet_v2_canonical.jpg", p, "sim", meta, lambda s, t: sm["small"][s, t], p["rows"][:, 0] < ns, H, np.random.default_rng(3), 12,
                 title=f"{tag} M1 v2 canonical held-out: green pressed, red W pick (c64 motion), cyan true move (telemetry)")
    return {"info": info, "m1s": m1s, "m1r": m1r, "st": st, "m2s": m2s, "m2r": m2rb, "ck": ck}


def last_log_before(path, minutes):
    best = None
    if Path(path).exists():
        for line in Path(path).read_text().splitlines():
            e = json.loads(line)
            if e.get("event") == "interval" and minutes is not None and e["minutes"] <= minutes + 0.01:
                best = e
    return best


def cmd_grade2(a):
    dev = torch.device(a.device)
    torch.cuda.set_device(dev)
    r = grade2(a.ckpt, a.tag, dev, a.card, sheets=not a.no_sheets)
    if a.ref:
        jdump(Path(a.card) / "milestones" / "ref_run2_real.json", r["m1r"])


def cmd_watch2(a):
    import shutil
    dev = torch.device(a.device)
    torch.cuda.set_device(dev)
    card = Path(a.card)
    learn, ms, status = card / "learn", card / "milestones", card / "status.jsonl"
    stops = [card / "data" / "STOP_a0", card / "data" / "STOP_a1"]
    done, tags = set(), {}
    for x in (status.read_text().splitlines() if status.exists() else []):
        if x.strip():
            e = json.loads(x)
            done.add(e["tag"])
            if e.get("minutes_total") is not None:
                done.add(f"L{round(e['minutes_total'])}")

    def lineage_tag(p):
        # one tag per lineage minute, so a resumed run's ckpt_15min never collides with an earlier one
        if p not in tags:
            tags[p] = f"L{round(torch.load(p, map_location='cpu', weights_only=False)['minutes_total'])}"
        return tags[p]
    say = lambda s: print(time.strftime("%H:%M:%S ") + s, flush=True)
    while not (ms / "STOP").exists():
        free = shutil.disk_usage(card).free / 1e9
        if free < 300 and not all(p.exists() for p in stops):
            for p in stops:
                p.write_text(f"stop rule (b): free disk {free:.0f} GB < 300 GB at {time.strftime('%F %T')}")
            say(f"STOP RULE (b) fired: free disk {free:.0f} GB; actors told to stop")
        dl = (card / "DEADLINE").read_text().strip() if (card / "DEADLINE").exists() else None
        if dl and time.strftime("%Y-%m-%d %H:%M") >= dl and not (learn / "STOP").exists():
            for p in stops + [learn / "STOP"]:
                p.write_text(f"hard cap {dl} reached (DEADLINE) at {time.strftime('%F %T')}")
            say(f"DEADLINE {dl} reached: actors and learner told to stop")
        if not (ms / "ENC2_DONE").exists():
            time.sleep(30)
            continue
        ref = json.loads((ms / "ref_run2_real.json").read_text()) if (ms / "ref_run2_real.json").exists() else None
        ready = [p for p in sorted(card.glob("learn*/ckpt_*.pt"), key=lambda q: q.stat().st_mtime) if time.time() - p.stat().st_mtime > 30]
        todo = [p for p in ready if lineage_tag(p) not in done]
        if todo:
            p = todo[0]
            tag = lineage_tag(p)
            try:
                r = grade2(str(p), tag, dev, card)
                line = v2_status(tag, r["ck"], r["m1s"], r["m1r"], r["st"], r["m2s"], r["m2r"], ref, last_log_before(p.parent / "log.jsonl", r["ck"].get("minutes")))
                line["ckpt"], line["graded_at"] = str(p.relative_to(card)), time.strftime("%F %T")
                with open(status, "a") as f:
                    f.write(json.dumps(line) + "\n")
                say(f"graded {p} as {tag}")
            except Exception as e:
                import traceback
                traceback.print_exc()
                (ms / f"FAILED_{tag}.txt").write_text(repr(e))
            done.add(tag)
            torch.cuda.empty_cache()
            continue
        finished = all((q / "LEARN_DONE").exists() for q in card.glob("learn*") if any(q.glob("ckpt_*.pt")))
        if dl and time.strftime("%Y-%m-%d %H:%M") >= dl and finished and not todo:
            break  # past the deadline with every learner folder finished; a later shift that extends DEADLINE restarts it
        time.sleep(30)
    (ms / "WATCH2_DONE").write_text(time.strftime("%F %T"))


def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("encode")
    c.add_argument("--device", default="cuda:2")
    c.add_argument("--what", default="real,sim")
    c.add_argument("--games", default="sm64,doom")
    c.add_argument("--worlds", type=int, default=48)
    c.add_argument("--ticks", type=int, default=384)
    c.add_argument("--seed", type=int, default=7100)
    c.add_argument("--n16", type=int, default=16)
    for name in ("r0", "r2", "r0b"):
        c = sp.add_parser(name)
        c.add_argument("--device", default="cuda:2")
    c = sp.add_parser("grade")
    c.add_argument("--device", default="cuda:2")
    c.add_argument("--ckpt", required=True)
    c.add_argument("--tag", required=True)
    c.add_argument("--no-sheets", action="store_true")
    c.add_argument("--m1-only", action="store_true")
    sp.add_parser("curve")
    c = sp.add_parser("watch")
    c.add_argument("--device", default="cuda:2")
    c.add_argument("--minutes", type=float, default=150)
    c = sp.add_parser("babble2")
    c.add_argument("--device", default="cuda:2")
    c.add_argument("--out", required=True)
    c.add_argument("--seed", type=int, default=6100)
    c.add_argument("--episodes", default="0.75:48-96,0.25:256-640")
    c.add_argument("--worlds", type=int, default=256)
    c.add_argument("--ticks", type=int, default=800)
    c = sp.add_parser("encode2")
    c.add_argument("--device", default="cuda:2")
    c.add_argument("--out", required=True)
    c.add_argument("--seed", type=int, default=7300)
    c.add_argument("--worlds", type=int, default=32)
    c.add_argument("--ticks", type=int, default=384)
    c.add_argument("--n-small", type=int, default=16)
    c = sp.add_parser("grade2")
    c.add_argument("--device", default="cuda:2")
    c.add_argument("--card", required=True)
    c.add_argument("--ckpt", required=True)
    c.add_argument("--tag", required=True)
    c.add_argument("--no-sheets", action="store_true")
    c.add_argument("--ref", action="store_true")
    c = sp.add_parser("watch2")
    c.add_argument("--device", default="cuda:2")
    c.add_argument("--card", required=True)
    a = p.parse_args()
    {"encode": cmd_encode, "r0": cmd_r0, "r2": cmd_r2, "r0b": cmd_r0b, "grade": cmd_grade, "watch": cmd_watch, "curve": cmd_curve,
     "babble2": cmd_babble2, "encode2": cmd_encode2, "grade2": cmd_grade2, "watch2": cmd_watch2}[a.cmd](a)


if __name__ == "__main__":
    main()
