import argparse
import collections
import json
import math
import os
import queue
import re
import sys
import threading
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.one import CHUNK, NA, NMEM, NPLACE, NSC, NTASK, STICK, Net, TwoHot, densify, fetch, fit_state, kl_probs, live, mem_tick, move_code, own_pay, pad32, policy, publish, spread, train_loss, windows

SC_KEEP = [0, 1, 2, 3, 4, 5, 8, 9]
CORE = Path("/home/yezus/agent/runs/core")


def jsonl(path, row):
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def npz_memmap(path, key):
    with zipfile.ZipFile(path) as zf:
        info = zf.getinfo(key + ".npy")
        assert info.compress_type == 0, f"{key} is compressed in {path}"
        with open(path, "rb") as f:
            f.seek(info.header_offset)
            h = f.read(30)
            off = info.header_offset + 30 + int.from_bytes(h[26:28], "little") + int.from_bytes(h[28:30], "little")
            f.seek(off)
            version = np.lib.format.read_magic(f)
            shape, fortran, dtype = getattr(np.lib.format, f"read_array_header_{version[0]}_{version[1]}")(f)
            data = f.tell()
    return np.memmap(path, dtype=dtype, mode="r", offset=data, shape=shape, order="F" if fortran else "C")


def sensed_pain(sc, lid, order, need=3):
    hp = np.where(sc[..., 1].astype(np.float32) > 0.5, np.rint(sc[..., 0].astype(np.float32) * 8), -1).astype(np.int16)
    out = np.zeros(hp.shape, np.float32)
    for b in range(hp.shape[1]):
        ref, ref_lid, run_v, run_n = -1, None, -1, 0
        for k in order:
            v, l = int(hp[k, b]), int(lid[k, b])
            if l != ref_lid:
                ref, ref_lid, run_v, run_n = -1, l, -1, 0
            if v < 0:
                run_n = 0
                continue
            run_n = run_n + 1 if v == run_v else 1
            run_v = v
            if run_n >= need:
                if 0 <= v < ref:
                    out[k, b] = ref - v
                ref = v
    return out


class Frozen:
    def __init__(self, path, pp=None, final=1500, pl=None):
        z = np.load(path)
        self.x = npz_memmap(path, "x")
        self.c, self.n = self.x.shape[:2]
        self.meta = np.array([int(z["t"]), 0, 0, 0])
        for k in ("a", "r", "G", "f", "dead", "h"):
            setattr(self, k, np.ascontiguousarray(z[k]))
        live = "jd" in z.files
        sc = np.asarray(z["sc"]) if "sc" in z.files else np.zeros((self.c, self.n, NSC), np.float16)
        self.sc = (sc if live or sc.shape[-1] == NSC else sc[..., SC_KEEP]).astype(np.float16)
        self.lit = np.asarray(z["lit"]) if live else np.ones((self.c, self.n), bool)
        self.lid = np.asarray(z["lid"]) if live else np.zeros((self.c, self.n), np.int32)
        self.rt = np.asarray(z["rt"]) if live else np.full((self.c, self.n), np.nan, np.float16)
        self.pp = np.asarray(z["pp"]) if live else np.load(pp) if pp and pp != "-" else np.zeros((self.c, self.n, NA), np.float16)
        self.tg = np.asarray(z["tg"]) if live else np.tile(np.arange(self.n, dtype=np.int16), (self.c, 1))
        self.adv = np.asarray(z["adv"]) if "adv" in z.files else np.full((self.c, self.n, 4), -1, np.int16)
        self.ev = np.asarray(z["ev"]) if "ev" in z.files else np.full((self.c, self.n), -1, np.int8)
        self.tk = np.asarray(z["tk"]) if "tk" in z.files else np.full((self.c, self.n), -1, np.int16)
        self.mem = np.asarray(z["mem"]) if "mem" in z.files else np.zeros((self.c, self.n, NMEM), np.float16)
        self.pl = np.load(pl).astype(np.int16) if pl and pl != "-" else np.asarray(z["pl"]) if "pl" in z.files else np.full((self.c, self.n), -1, np.int16)
        mode = np.asarray(z["mode"]) if "mode" in z.files else None
        self.kw = np.where(mode == 3, 0.0, 1.0).astype(np.float16) if mode is not None and "kw" not in z.files else np.asarray(z["kw"]) if "kw" in z.files else np.ones((self.c, self.n), np.float16)
        self.pr = np.zeros((self.c, self.n, NA), np.float16)
        self.hot = np.asarray(z["hot"]) if "hot" in z.files else np.zeros((self.c, self.n), bool)
        order = (self.t + np.arange(self.c)) % self.c if self.t >= self.c else np.arange(self.t)
        if not live:
            o2 = (self.t + np.arange(self.c)) % self.c
            self.lid[o2] = np.cumsum(self.f[o2], 0).astype(np.int32)
        pain = np.asarray(z["pain"], np.float32) if "pain" in z.files else np.zeros((self.c, self.n), np.float32)
        self.pain = np.abs(pain) if np.abs(pain).sum() > 0 else sensed_pain(self.sc, self.lid, order)
        if live:
            self.jd = np.asarray(z["jd"])
        else:
            o2 = (self.t + np.arange(self.c)) % self.c
            self.jd = np.zeros((self.c, self.n), bool)
            self.jd[o2[: self.c - final]] = True

    @property
    def t(self):
        return int(self.meta[0])

    def lo(self):
        return max(0, self.t - self.c)


def teacher(a):
    from couch.agent.squirrel import load
    if not Path(a.ckpt).exists():
        raise SystemExit(f"no checkpoint at {a.ckpt}: the squirrel loader would silently build an untrained network")
    dev = torch.device(a.device)
    z = np.load(a.replay)
    x = npz_memmap(a.replay, "x")
    c, n = x.shape[:2]
    t = int(z["t"])
    acts, firsts, sc = z["a"], z["f"], z["sc"]
    ag = load(a.ckpt, n, dev, learn=False, replay=False)
    out = np.zeros((c, n, NA), np.float16)
    t0 = time.time()
    for j in range(c):
        s = (t + j) % c
        ag.prev = acts[s]
        ag.observe(np.ascontiguousarray(x[s]), np.zeros(n, np.float32), firsts[s], sc=sc[s])
        with torch.no_grad(), ag.amp():
            lg = ag.actor(torch.cat([ag.h, ag.z], -1), ag.gfeat, ag.gmask).float()
        p, b = policy(lg)
        if j >= a.burn:
            out[s] = torch.cat([p, b], -1).cpu().numpy().astype(np.float16)
        if j % 5000 == 0:
            print(json.dumps({"tick": j, "of": c, "s": round(time.time() - t0, 1)}), flush=True)
    np.save(a.out, out)
    on = out[..., :STICK].astype(np.float32).sum(-1) > 0.5
    peak = float(out[..., :STICK].astype(np.float32).max(-1)[on].mean())
    print(json.dumps({"saved": a.out, "rows": int(c), "bodies": int(n), "s": round(time.time() - t0, 1), "stick_peak_mean": round(peak, 4), "ckpt": a.ckpt}), flush=True)
    if peak < 0.1:
        raise SystemExit(f"teacher choices are nearly uniform (mean peak {peak:.3f}): not a trained network")


def prefetcher(rings, weights, seed, B, T, bodies, dev, depth=3):
    q = queue.Queue(depth)

    def work(k):
        rng = np.random.default_rng([seed, k])
        while True:
            i = rng.choice(len(rings), p=weights)
            s, b = windows(rings[i], rng, B, T, bodies=bodies[bodies < rings[i].n])
            q.put(fetch(rings[i], s, b, T, "cpu", rng=rng))

    for k in range(2):
        threading.Thread(target=work, args=(k,), daemon=True).start()
    while True:
        bt = q.get()
        yield {k: v.to(dev, non_blocking=True) for k, v in bt.items()}


def weights_for(a):
    return {"rec": 1.0, "cons": a.cons_w, "dec": 0.25, "v": 1.0, "rew": 1.0, "dead": 1.0, "pain": 1.0, "prog": getattr(a, "prog_w", 1.0), "imag": 0.25, "awr": getattr(a, "awr", 1.0),
            "kl": a.kl, "kr": getattr(a, "kr", 0.5), "sig": getattr(a, "sig", 0.5), "beta": getattr(a, "beta", 1.0), "goal": 1.0, "gpi": 1.0, "place": 0.5, "inv": 0.5,
            "sil": getattr(a, "sil", 1.0), "sil_other": getattr(a, "sil_other", 0.1), "step": getattr(a, "step_w", 0.0), "estart": float(getattr(a, "event_starts", 0)),
            "task": getattr(a, "task", 0.0), "mem": getattr(a, "mem", 0.0)}


def finite_step(net, opt, loss, clip=10.0):
    if not torch.isfinite(loss):
        opt.zero_grad(set_to_none=True)
        return None
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(net.parameters(), clip)
    if not math.isfinite(float(gn)):
        opt.zero_grad(set_to_none=True)
        return None
    opt.step()
    return float(gn)


def fit(a):
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    dev = torch.device(a.device)
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    pls = a.pl if a.pl else ["-"] * len(a.replays)
    rings = [Frozen(p, pp, pl=pl) for p, pp, pl in zip(a.replays, a.pp, pls)]
    weights = np.array([r.c * r.n for r in rings], float)
    weights /= weights.sum()
    train_bodies = np.arange(a.held)
    torch.manual_seed(a.seed)
    net = (load_net(a.init, dev)[0].train() if a.init else Net(a.size, ctx=a.ctx).to(dev)).to(memory_format=torch.channels_last)
    th = TwoHot().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01, eps=1e-6)
    w = weights_for(a)
    nparam = sum(p.numel() for p in net.parameters())
    json.dump(vars(a) | {"params": nparam}, open(run / "config.json", "w"), indent=1)
    batches = prefetcher(rings, weights, a.seed, a.bs, a.P + a.T, train_bodies, dev)
    t0 = t_log = t_keep = time.time()
    u, acc, cnt, skips = 0, {}, 0, 0
    while time.time() - t0 < a.minutes * 60:
        bt = next(batches)
        lr = a.lr * min(1.0, (u + 1) / a.warm)
        for g in opt.param_groups:
            g["lr"] = lr
        with torch.autocast("cuda", torch.bfloat16):
            loss, st = train_loss(net, th, bt, a.P, w, S=a.S, KD=a.KD, pi_on=False)
        gn = finite_step(net, opt, loss)
        if gn is None:
            skips += 1
            if skips > 50:
                raise SystemExit("50 updates in a row with a non-finite loss or gradient")
            continue
        skips = 0
        u += 1
        cnt += 1
        for k, v in (st | {"g": gn, "loss": float(loss)}).items():
            acc[k] = acc.get(k, 0.0) + v
        now = time.time()
        if now - t_log >= 60:
            row = {"minutes": round((now - t0) / 60, 2), "updates": u, "updates_per_s": round(cnt / (now - t_log), 2)} | {k: round(v / cnt, 5) for k, v in acc.items()}
            jsonl(run / "fit.jsonl", row)
            print(json.dumps(row), flush=True)
            acc, cnt, t_log = {}, 0, now
        if now - t_keep >= a.keep_min * 60:
            publish({"kind": "one", "cfg": net.cfg, "net": net.state_dict(), "updates": u}, run / f"ckpt_u{u}.pt")
            t_keep = now
    publish({"kind": "one", "cfg": net.cfg, "net": net.state_dict(), "updates": u, "opt": opt.state_dict()}, run / "net.pt")
    print(json.dumps({"done": u, "params": nparam}), flush=True)


def load_net(path, dev):
    if str(path).startswith("fresh:"):
        net = Net(str(path)[6:]).to(dev)
        return net.eval(), {"kind": "one", "cfg": net.cfg, "net": net.state_dict(), "updates": 0}
    s = torch.load(path, map_location=dev, weights_only=False)
    net = Net(s["cfg"]["size"], ctx=s["cfg"]["ctx"]).to(dev)
    missing, bad = fit_state(net, s["net"])
    if bad:
        raise SystemExit(f"{path} does not fit the one network: missing {bad}")
    if missing:
        s = dict(s, opt=None)
    return net.eval(), s


@torch.no_grad()
def evaluate(a):
    dev = torch.device(a.device)
    net, s = load_net(a.ckpt, dev)
    th = TwoHot().to(dev)
    rng = np.random.default_rng(a.seed)
    out = {"ckpt": a.ckpt, "updates": s.get("updates")}
    held = np.arange(a.held, 32)
    horizons = [int(k) for k in a.horizons.split(",")]
    KMAX = max(horizons)
    for path, pp in zip(a.replays, a.pp):
        ring = Frozen(path, pp)
        name = Path(path).stem
        auc = {k: [] for k in horizons}
        pred = {k: [] for k in horizons}
        pers = {k: [] for k in horizons}
        edit = {k: [] for k in horizons}
        lat = {k: [] for k in horizons}
        death_s, death_y, v_pred, v_true, kl, top1 = [], [], [], [], [], []
        for _ in range(a.batches):
            sb = windows(ring, rng, a.bs, a.P + a.T, bodies=held)
            bt = {k: v.to(dev) for k, v in fetch(ring, *sb, a.P + a.T, "cpu").items()}
            T = bt["x"].shape[1] - 1
            with torch.autocast("cuda", torch.bfloat16):
                h = net(bt["x"][:, :T], bt["a"][:, :T], bt["sc"][:, :T], bt["f"][:, :T]).float()
            B = h.shape[0]
            act = bt["a"][:, 1:T + 1]
            t0 = torch.randint(a.P, T - CHUNK * KMAX - 1, (B, a.S), device=dev)
            bi = torch.arange(B, device=dev)[:, None].expand(B, a.S)
            bb = bi.reshape(-1)
            N = len(bb)
            M = a.shuffles
            seqs = torch.stack([act[bi, t0 + j] for j in range(CHUNK * KMAX)], 2).reshape(N, CHUNK * KMAX, -1)
            alt = seqs[torch.randint(0, N, (N, M), device=dev)]
            ed = seqs.clone()
            ed[..., 1:4] = 1 - ed[..., 1:4].clamp(max=1)
            allseq = torch.cat([seqs[:, None], alt, ed[:, None]], 1).reshape(N * (M + 2), CHUNK * KMAX, -1)
            hh = h[bi, t0].reshape(N, -1).repeat_interleave(M + 2, 0)
            alive = torch.ones(N * (M + 2), device=dev)
            for k in range(1, KMAX + 1):
                ach = pad32(allseq[:, CHUNK * (k - 1):CHUNK * k]).to(dev)
                with torch.autocast("cuda", torch.bfloat16):
                    hh = net.dyn(hh, ach).float()
                alive = alive * (1 - torch.sigmoid(net.dead(hh).float()[:, 0]))
                if k in horizons:
                    tgt = h[bb, (t0 + CHUNK * k).reshape(-1)]
                    d = (hh.view(N, M + 2, -1) - tgt[:, None]).pow(2).mean(-1)
                    auc[k].append(((d[:, 1:M + 1] > d[:, :1]).float() + 0.5 * (d[:, 1:M + 1] == d[:, :1]).float()).mean(-1).cpu())
                    edit[k].append(((d[:, M + 1] > d[:, 0]).float() + 0.5 * (d[:, M + 1] == d[:, 0]).float()).cpu())
                    lat[k].append((d[:, 0] / (h[bi, t0].reshape(N, -1) - tgt).pow(2).mean(-1).clamp(min=1e-8)).cpu())
                    real = hh.view(N, M + 2, -1)[:, 0]
                    with torch.autocast("cuda", torch.bfloat16):
                        xp = net.dec(real).float()
                    xt = (bt["x"][bb, (t0 + CHUNK * k).reshape(-1)].float() / 32).clamp(-4, 4)
                    x0 = (bt["x"][bb, t0.reshape(-1)].float() / 32).clamp(-4, 4)
                    pred[k].append((xp - xt).pow(2).mean((1, 2, 3)).cpu())
                    pers[k].append((x0 - xt).pow(2).mean((1, 2, 3)).cpu())
                if k == 10:
                    risk = 1 - alive.view(N, M + 2)[:, 0]
                    lab = torch.stack([bt["dead"][bb, (t0.reshape(-1) + j)] for j in range(1, CHUNK * 10 + 1)], 1).any(1)
                    death_s.append(risk.cpu())
                    death_y.append(lab.cpu())
            vl = net.values(h[:, a.P:], th)
            jm = bt["jd"][:, a.P:T].bool()
            v_pred.append(vl[..., 0][jm].cpu())
            v_true.append(bt["G"][:, a.P:T][jm].cpu())
            ppm = bt["pp"][:, a.P:T].float()
            has = ppm.sum(-1) > 0.5
            if has.any():
                lg = net.pi(h[:, a.P:]).float()
                p1, b1 = policy(lg)
                p0, b0 = ppm[..., :STICK].clamp(min=1e-6), ppm[..., STICK:].clamp(1e-6, 1 - 1e-6)
                k_ = (p0 * (p0.log() - p1.log())).sum(-1) + (b0 * (b0.log() - b1.log()) + (1 - b0) * ((1 - b0).log() - (1 - b1).log())).sum(-1)
                kl.append(k_[has].cpu())
                top1.append((p1.argmax(-1) == p0.argmax(-1))[has].float().cpu())
        r = {"auc_executed_vs_shuffled": {f"{k * CHUNK / 10:.1f}s": round(float(torch.cat(auc[k]).mean()), 4) for k in horizons},
             "auc_executed_vs_button_edit": {f"{k * CHUNK / 10:.1f}s": round(float(torch.cat(edit[k]).mean()), 4) for k in horizons},
             "latent_vs_persistence": {f"{k * CHUNK / 10:.1f}s": round(float(torch.cat(lat[k]).median()), 4) for k in horizons},
             "pred_vs_persistence": {f"{k * CHUNK / 10:.1f}s": round(float(torch.cat(pred[k]).mean() / torch.cat(pers[k]).mean()), 4) for k in horizons}}
        ds, dy = torch.cat(death_s), torch.cat(death_y)
        if dy.any() and (~dy).any():
            pos, neg = ds[dy], ds[~dy]
            r["death_auc_3s"] = round(float((pos[:, None] > neg[None]).float().mean() + 0.5 * (pos[:, None] == neg[None]).float().mean()), 4)
            r["deaths"] = int(dy.sum())
        vp, vt = torch.cat(v_pred), torch.cat(v_true)
        if len(vp) > 10:
            r["value_corr"] = round(float(torch.corrcoef(torch.stack([vp, vt]))[0, 1]), 4)
        if kl:
            r["kl_to_teacher"] = round(float(torch.cat(kl).mean()), 4)
            r["stick_top1_agree"] = round(float(torch.cat(top1).mean()), 4)
        out[name] = r
        print(json.dumps({name: r}), flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


BUTTONS = ("A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN", "START")
NB = 7
NOPAD = np.array([12] + [0] * NB, np.uint8)
ZT = 3
PERIOD = 3600.0


def pads(act, n):
    out = np.zeros((n, 1 + len(BUTTONS)), np.int64)
    out[:, :1 + NB] = act
    return out


def smooth3(v):
    v = np.asarray(v, np.float64)
    return np.convolve(np.pad(v, 1, mode="edge"), np.ones(3) / 3, mode="valid")


def combo_masks(texts, names):
    idx = {n.upper().replace("-", "_"): j for j, n in enumerate(names)}
    out = []
    for s in texts or []:
        steps = []
        clean = re.sub(r"\b(STICK|HOLD|HELD|STILL|STAND|STANDING|NEUTRAL)\b", " ", str(s).upper().replace("-", "_"))
        for step in re.split(r",|\bTHEN\b|;|->", clean):
            parts = [p for p in re.split(r"\+|\s+", step) if p]
            bits = [idx[p] for p in parts if p in idx]
            if parts and bits and len(bits) == len(parts):
                steps.append(sum(1 << b for b in set(bits)))
            elif parts:
                steps = []
                break
        if steps:
            out.append(tuple(steps[:4]))
    return sorted(set(out))


def says_still(texts):
    return any(re.search(r"\b(still|neutral|stand(ing)? still|no direction)\b", str(s).lower()) for s in texts or [])


def relabel(ring, i, lo, hi, rows, vals, bar, scale=5.0, theta=0.1):
    if not (ring.lo() <= lo and hi < ring.t) or len(vals) < 3:
        return None
    s = np.arange(lo, hi + 1)
    dead = ring.dead[s % ring.c, i].copy()
    old = ring.paid(s, i)
    for j in np.flatnonzero((np.abs(old) > 1e-9) & ~dead):
        ring.reward(int(s[j]), i, -float(old[j]))
    sm = smooth3(vals)
    top, paid, at = float(bar), 0.0, []
    for k in range(len(sm)):
        g = (sm[k] - top) / scale
        if g >= theta:
            row = int(rows[k])
            if lo <= row <= hi and not ring.dead[row % ring.c, i]:
                ring.reward(row, i, float(g))
                paid += g
                at.append(row)
            top = sm[k]
    return {"old": round(float(old[(np.abs(old) > 1e-9) & ~dead].sum()), 4), "new": round(paid, 4), "writes": len(at), "peak": round(float(sm.max()), 2), "bar": round(float(bar), 2), "rows": at}


class TerraBar:
    def __init__(self, q=50.0, w=64, need=24):
        self.q, self.w, self.need, self.hist = float(q), int(w), int(need), []

    def value(self):
        return float(np.percentile(self.hist[-self.w:], self.q)) if len(self.hist) >= self.need else None

    def add(self, vals):
        self.hist.append(float(smooth3(vals).max()))


class Senses:
    def __init__(self, n, device, reader):
        from couch.agent.climb import Sense
        from couch.agent.hud import Reader
        from couch.agent.replay import Tokens
        from couch.perception.encoder import Eyes
        self.n, self.dev = n, torch.device(device)
        self.eyes = Eyes(self.dev, batch_size=n)
        self.tokens = Tokens().to(self.dev)
        self.tokens.load_state_dict({k[7:]: v for k, v in torch.load(CORE / "senses" / "tokens_start.pt", map_location="cpu", weights_only=False)["net"].items() if k.startswith("tokens.")})
        self.lives = Reader(str(CORE / "senses" / "lives_head.pt"), self.dev)
        self.counters = Reader(reader, self.dev) if reader else None
        self.sense = Sense(n, 0.1252)
        self.read = None

    @torch.no_grad()
    def __call__(self, t, frames, first):
        tok = self.tokens.encode(self.eyes(frames)[0])
        lum = frames[:, ::4, ::4].reshape(self.n, -1).mean(1)
        dark = (lum < 24) | (lum > 250)
        lives = np.where(dark, -1, self.lives(frames)["lives"])
        mt = tok.float().mean((1, 2)).cpu().numpy()
        self.read = self.counters(frames) if self.counters is not None else None
        return tok, lives, dark, self.sense.step(t, dark, lives, mt, first)


class Scalars:
    def __init__(self, n):
        self.n = n
        self.health, self.lives, self.t_restart, self.life0 = np.full(n, -1.0), np.full(n, -1.0), np.zeros(n), np.full(n, -1)

    def step(self, t, first, dark, sensed, lives, counters, start):
        first, dark = np.asarray(first, bool), np.asarray(dark, bool)
        self.t_restart[first] = t
        new = first | (np.asarray(start) != self.life0)
        self.health[new], self.life0 = -1.0, np.asarray(start).copy()
        s = np.asarray(sensed, float)
        self.health = np.where((s >= 0) & ~dark, s, self.health)
        lv = np.asarray(lives, float)
        self.lives = np.where((lv >= 0) & ~dark, lv, self.lives)
        sc = np.zeros((self.n, NSC), np.float32)
        sc[:, 0], sc[:, 1] = np.clip(self.health, 0, 8) / 8.0, self.health >= 0
        sc[:, 2], sc[:, 3] = np.clip(self.lives, 0, 8) / 8.0, self.lives >= 0
        if counters is not None:
            sc[:, 4], sc[:, 5] = np.clip(counters.coin_ref, 0, 100) / 100.0, np.clip(counters.star_ref, 0, 120) / 120.0
        sc[:, 6] = np.clip(t - self.t_restart, 0, PERIOD) / PERIOD
        sc[:, 7] = np.clip(t - np.asarray(start), 0, PERIOD) / PERIOD
        return sc


class Telem:
    COLS = ("level", "pos", "health", "action", "stars")

    def __init__(self, run):
        self.dir, self.rows, self.k0 = Path(run) / "telem", [], 0
        self.dir.mkdir(parents=True, exist_ok=True)

    def add(self, t, tel):
        if not self.rows:
            self.k0 = t
        self.rows.append((tel["level"].astype(np.int16), np.stack([tel["x"], tel["y"], tel["z"]], 1).astype(np.float32), tel["health"].astype(np.int16),
                          tel["action"].astype(np.uint32), tel["stars"].astype(np.int16)))
        if len(self.rows) >= 600:
            self.flush()

    def flush(self):
        if self.rows:
            np.savez(self.dir / f"t{self.k0:08d}.npz", **{c: np.stack([r[j] for r in self.rows]) for j, c in enumerate(self.COLS)})
            self.rows = []


class Archive:
    def __init__(self, run, every=1000):
        self.dir, self.every, self.buf, self.t0, self.threads = Path(run) / "archive", every, [], 0, []
        self.dir.mkdir(parents=True, exist_ok=True)

    def add(self, t, frames, act, lives, first):
        import cv2
        if not self.buf:
            self.t0 = t
        self.buf.append(([cv2.resize(f, (96, 72), interpolation=cv2.INTER_AREA) for f in frames], act, lives, first))
        if len(self.buf) >= self.every:
            self.flush()

    def flush(self):
        if not self.buf:
            return
        buf, t0, self.buf = self.buf, self.t0, []
        th = threading.Thread(target=self._write, args=(buf, t0), daemon=True)
        th.start()
        self.threads = [x for x in self.threads if x.is_alive()] + [th]

    def _write(self, buf, t0):
        import cv2
        jp = [cv2.imencode(".jpg", f[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])[1] for row in buf for f in row[0]]
        off = np.cumsum([0] + [len(j) for j in jp])
        np.savez(self.dir / f"a{t0:08d}.npz", jpg=np.concatenate(jp), off=off, act=np.stack([r[1] for r in buf]), lives=np.stack([r[2] for r in buf]),
                 first=np.stack([r[3] for r in buf]), n=len(buf[0][0]))

    def close(self):
        self.flush()
        for th in self.threads:
            th.join()


def pick_reviews(cand, spans, k, own, rng):
    sp = [spans.get((q[0], q[1]), (0, 0, -1e9, "", -1e9, 0)) for q in cand]
    claim = np.array([x[4] if own and len(x) > 4 else x[2] for x in sp])
    new = np.array([x[5] if len(x) > 5 else 0 for x in sp])
    order = np.argsort(-claim, kind="stable")
    hot = [cand[j] for j in order[:k // 2]]
    nov = [cand[j] for j in sorted(order[k // 2:], key=lambda j: -new[j])[:k // 4] if new[j] > 0]
    rest = [q for q in cand if q not in hot and q not in nov]
    return hot, nov, hot + nov + [rest[j] for j in rng.permutation(len(rest))[:k - len(hot) - len(nov)]]


class FrontierPay:
    def __init__(self, n, need=20, keep=400):
        self.need, self.keep = need, keep
        self.best, self.peak, self.claim, self.hist, self.ref = np.zeros(n), np.full(n, -np.inf), np.zeros(n), [], None

    def level(self):
        return float(np.median(self.ref)) if self.ref is not None else None

    def phi(self, p):
        return float(np.maximum(0.0, p - self.ref).mean())

    def reset(self, i):
        if np.isfinite(self.peak[i]):
            self.hist.append(float(self.peak[i]))
        self.best[i], self.peak[i], self.claim[i] = 0.0, -np.inf, 0.0
        if len(self.hist) >= self.need:
            self.ref = np.asarray(self.hist[-self.keep:], np.float64)
            for j in np.flatnonzero(np.isfinite(self.peak)):
                self.best[j] = self.phi(self.peak[j])

    def __call__(self, phis, lit):
        out = []
        for i in np.flatnonzero(lit):
            p = float(phis[i])
            if p <= self.peak[i]:
                continue
            first = not np.isfinite(self.peak[i])
            self.peak[i] = p
            if self.ref is None:
                continue
            v = self.phi(p)
            g = 0.0 if first else v - self.best[i]
            self.best[i] = v
            if g > 1e-4:
                self.claim[i] += g
                out.append((int(i), g))
        return out


class Lives:
    def __init__(self, run, n, lid0=0):
        self.path, self.n = Path(run) / "lives.jsonl", n
        self.lid, self.start, self.paid, self.vpeak = np.full(n, int(lid0)), np.zeros(n, int), np.zeros(n), np.full(n, -1e9)
        self.claim, self.new, self.fires, self.peak = np.zeros(n), np.zeros(n, int), np.zeros(n, int), np.full(n, -1.0)
        self.spans = {}

    def end(self, i, t, why):
        jsonl(self.path, {"body": int(i), "life": int(self.lid[i]), "start": int(self.start[i]), "end": int(t), "why": why, "paid": round(float(self.paid[i]), 4),
                          "vpeak": round(float(self.vpeak[i]), 4), "claim": round(float(self.claim[i]), 4), "new_places": int(self.new[i]), "fires": int(self.fires[i]),
                          "peak": round(float(self.peak[i]), 4)})
        star = 1e6 if why == "star" else 0.0
        self.spans[(int(i), int(self.lid[i]))] = (int(self.start[i]), int(t), float(self.vpeak[i]) + star, why, float(self.claim[i]) + star, int(self.new[i]))
        self.lid[i] += 1
        self.start[i], self.paid[i], self.vpeak[i], self.claim[i], self.new[i], self.fires[i], self.peak[i] = t, 0.0, -1e9, 0.0, 0, 0, -1.0

    def mark_star(self, i, t):
        for k, s in self.spans.items():
            if k[0] == i and s[0] <= t < s[1] and s[3] != "star":
                self.spans[k] = (s[0], s[1], s[2] + 1e6, "star", s[4] + 1e6, s[5])


def label(ring, i, row, lo, hi, j):
    if ring is None or not (ring.lo() <= row < ring.t):
        return 0
    rs = np.arange(max(int(lo), ring.lo()), min(int(hi), ring.t - 1) + 1)
    k, r0 = rs % ring.c, row % ring.c
    m = (ring.lit[k, i] == ring.lit[r0, i]) & (ring.lid[k, i] == ring.lid[r0, i])
    ring.pl[k[m], i] = j
    return int(m.sum())


TOUR = {"type": "object", "properties": {"best": {"type": "array", "items": {"type": "integer"}}}, "required": ["best"], "additionalProperties": False}
PLAN = {"type": "object", "properties": {"steps": {"type": "array", "items": {"type": "object", "properties": {"n": {"type": "integer"}, "places": {"type": "array", "items": {"type": "integer"}}},
        "required": ["n", "places"], "additionalProperties": False}}}, "required": ["steps"], "additionalProperties": False}
CHECK = {"type": "object", "properties": {"frames": {"type": "array", "items": {"type": "object", "properties": {"n": {"type": "integer"}, "progress": {"type": "number"}},
         "required": ["n", "progress"], "additionalProperties": False}}, "done": {"type": "boolean"}, "milestone": {"type": "string"}, "other": {"type": "boolean"},
         "frame": {"type": "integer"}, "what": {"type": "string"}}, "required": ["frames", "done", "milestone", "other", "frame", "what"], "additionalProperties": False}


def key_of(s):
    return " ".join(str(s or "").lower().split())


def star_key(s):
    return " ".join(re.sub(r"[^a-z0-9 ]", "", str(s or "").lower().replace("\u2019", "'")).split())


def same_star(a, b):
    a, b = star_key(a), star_key(b)
    if not a or not b:
        return False
    short, long_ = sorted((a, b), key=len)
    return a == b or (len(short.split()) >= 2 and long_.endswith(" " + short))


def by_name(miles, rubrics, canon=star_key):
    plans = [json.load(open(f)).get("stars", []) for f in sorted(Path(rubrics).glob("stars*.json"), key=lambda f: int(f.stem[5:]) if f.stem[5:].isdigit() else 10 ** 6)]
    out = {}
    for (st, nm), mid in sorted(miles.items(), key=lambda kv: kv[1]):
        if len(st) <= 2:
            j = ord((st.upper() or "?")[0]) - 65
            hit = [pl[j]["star"] for pl in plans if 0 <= j < len(pl) and any(key_of(x.get("name")) == key_of(nm) for x in pl[j].get("milestones", []))]
            first = [pl[j]["star"] for pl in plans[:1] if 0 <= j < len(pl)]
            st = (hit or first or [st])[0]
        out.setdefault((canon(st), key_of(nm)), mid)
    return out


def own_weights(front, w, allow):
    n = front.n
    out = np.ones(n) if w is None else np.asarray(w, np.float64).copy()
    out[(front.tgw[:n] > 0) & ~np.isin(front.mile[:n], list(allow))] = 0.0
    return out


def unique_ids(miles):
    out, seen, top = {}, set(), max(miles.values(), default=-1)
    for k, v in miles.items():
        if v in seen:
            top += 1
            v = top
        seen.add(v)
        out[k] = v
    return out


class Places:
    SCHEMA = {"type": "object", "properties": {"canon": {"type": "array", "items": {"type": "string"}}, "map": {"type": "array", "items": {"type": "object", "properties": {
              "name": {"type": "string"}, "index": {"type": "integer"}}, "required": ["name", "index"], "additionalProperties": False}}}, "required": ["canon", "map"], "additionalProperties": False}

    def __init__(self, run, path="", most=NPLACE - 1, every=60.0):
        self.run, self.most, self.every = Path(run), most, every
        self.canon, self.map, self.pending, self.fut, self.t_next = [], {}, {}, None, 0.0
        if path and Path(path).exists():
            d = json.load(open(path))
            self.canon, self.map = list(d.get("canon", []))[:most], {k: int(v) for k, v in d.get("map", {}).items() if 0 <= int(v) < most}
        self.stats = {"named": 0, "labelled": 0, "mapped": 0, "asks": 0}

    @staticmethod
    def key(name):
        return " ".join(re.findall(r"[a-z0-9']+", str(name).lower()))

    def add(self, i, row, name, ring, lo=None, hi=None):
        k = self.key(name)
        if not k:
            return -1
        self.stats["named"] += 1
        lo, hi = (row, row) if lo is None else (lo, hi)
        j = self.map.get(k)
        if j is None:
            rows = self.pending.setdefault(k, [])
            if len(rows) < 200:
                rows.append((int(i), int(row), int(lo), int(hi)))
            if len(self.pending) > 20000:
                for q in sorted(self.pending, key=lambda q: len(self.pending[q]))[:5000]:
                    self.pending.pop(q)
            return -1
        self.stats["labelled"] += label(ring, i, row, lo, hi, j)
        return j

    def prompt(self, names, fixed=False):
        canon = "; ".join(f"{j}: {c}" for j, c in enumerate(self.canon)) or "(none yet)"
        how = ("Use only these canonical places and keep the list exactly as it is; give index -1 to a name that fits none of them. " if fixed else
               "When none fits, add a new canonical place with a short name of your own after the existing ones, keeping their order and indices. ")
        return ("You named the places shown in frames of an agent's own play of a video game. Group the names into canonical places a player would recognise, "
                f"at most {self.most} in all. The canonical places so far (index: name): {canon}. New names: " + "; ".join(names) + ". For every new name give the index of "
                "the canonical place it belongs to. " + how + "Answer with JSON {\"canon\": [<every canonical place name, the existing ones first, in order>], \"map\": "
                "[{\"name\": <a new name exactly as given>, \"index\": <its canonical index>}, ...]}.")

    def apply(self, ans, ring=None):
        canon = [str(c) for c in (ans or {}).get("canon") or []][:self.most]
        if canon[:len(self.canon)] == self.canon:
            self.canon = canon
        n = 0
        for m in (ans or {}).get("map") or []:
            k, j = self.key(m.get("name", "")), m.get("index")
            if k and isinstance(j, int) and 0 <= j < len(self.canon):
                self.map[k] = j
                for q in self.pending.pop(k, []):
                    self.stats["labelled"] += label(ring, q[0], q[1], q[2] if len(q) > 2 else q[1], q[3] if len(q) > 3 else q[1], j)
                n += 1
        self.stats["mapped"] += n
        self.save()
        return n

    def step(self, s2, ring, batch=300):
        if self.fut is not None and self.fut.done():
            ans, self.fut = self.fut.result(), None
            self.apply(ans, ring)
        if self.fut is None and self.pending and s2 is not None and time.time() >= self.t_next and not getattr(s2, "capped", False):
            names = sorted(self.pending, key=lambda k: -len(self.pending[k]))[:batch]
            self.fut = s2.ask(self.prompt(names), [], schema=self.SCHEMA, key=f"places{self.stats['asks']:04d}")
            self.stats["asks"] += 1
            self.t_next = time.time() + self.every

    def save(self):
        tmp = self.run / "places.json.tmp"
        json.dump({"canon": self.canon, "map": self.map}, open(tmp, "w"))
        os.replace(tmp, self.run / "places.json")


class Thinker:
    def __init__(self, a, run, ring, lives, s2, brief, held, places=None):
        from concurrent.futures import ThreadPoolExecutor
        from couch.agent.judge import REVIEW, ZOOM_EVENTS
        self.a, self.run, self.ring, self.lives, self.s2, self.brief, self.held, self.places = a, Path(run), ring, lives, s2, brief, held, places
        for d in ("rubrics", "judge_sheets"):
            (self.run / d).mkdir(parents=True, exist_ok=True)
        self.schema = {"type": "object", "properties": {"frames": REVIEW["properties"]["frames"], "buttons": {"type": "array", "items": {"type": "string"}},
                       "events": ZOOM_EVENTS["properties"]["events"], "star": {"type": "string"}, "milestone": {"type": "string"}, "at": {"type": "array", "items": {"type": "integer"}},
                       "still": {"type": "boolean"}, "place": {"type": "integer"}}, "required": ["frames", "buttons", "events", "star", "milestone", "at", "still", "place"],
                       "additionalProperties": False}
        self.own = bool(getattr(a, "own_pay", 1))
        self.rng = np.random.default_rng([a.seed, 7])
        self.pool = ThreadPoolExecutor(8)
        self.jpg, self.lid = {}, {}
        self.cur, self.born = np.full(lives.n, -1), np.zeros(lives.n, int)
        self.queue, self.pending, self.notes, self.asks = [], [], {}, {}
        self.tbar = TerraBar(50.0, 64, need=a.bar_need)
        if a.bar_from and Path(a.bar_from).exists():
            rows = [json.loads(x) for x in open(a.bar_from) if x.strip()]
            self.tbar.hist = [float(smooth3(r["progress"]).max()) for r in rows if r.get("kind") == "review" and len(r.get("progress") or []) >= 3][-64:]
        self.t_next = time.time() + 30.0
        self.stats = {"rounds": 0, "asked": 0, "answered": 0, "relabelled": 0, "relabel_new": 0.0, "zoom_asked": 0, "zoomed": 0, "judged": 0, "rated_rows": 0, "filled_rows": 0,
                      "tours": 0, "tour_won": 0, "clips": 0, "checks": 0, "check_answered": 0, "check_done": 0, "check_paid": 0.0, "check_reverted": 0, "check_dropped": 0}
        self.clipbuf = [collections.deque(maxlen=64) for _ in range(lives.n)]
        self.anchors, self.cq, self.checking, self.t_check, self.ev_rows, self.pins_out, self.off = {}, [], [], 0.0, {}, [], 0
        self.combos, self.pays, self.res, self.vault, self.rated, self.advice, self.note = [], [], None, None, [], [], None
        self.paid_rows, self.mtry, self.miles, self.mile_hist, self.cur_mile, self.place_hist = {}, {}, {}, [], -1, []
        self.cands, self.tour, self.t_tour, self.goals_out, self.mile_codes, self.mile_text = [], None, time.time() + 60.0, [], {}, {}
        self.last_tour, self.tour_t, self.ptry = -1, {}, {}
        self.task_ids = json.load(open(self.run / "task_ids.json")) if (self.run / "task_ids.json").exists() else {}
        p0 = self.run / "rubrics" / "stars0.json"
        for st in json.load(open(p0)).get("stars", []) if p0.exists() else []:
            self.canon(st.get("star"))
        self.saves = Path(getattr(a, "saves", "") or self.run / "sims")
        self.held_names = {int(k): list(v) for k, v in json.load(open(self.saves / "held.json")).items()} if (self.saves / "held.json").exists() else {}
        self.bm, self.bm_done, self.bm_life, self.t_live = np.full(lives.n, -1), np.full(lives.n, -1), np.full(lives.n, -1), np.zeros(lives.n)
        self.moved_on, self.live, self.goals_now, self.plc, self.phit, self.pcf, self.mplace, self.pfut, self.t_plan = [], {}, [], {}, {}, {}, {}, None, 0.0
        if (self.run / "mile_places.json").exists():
            self.mplace = {int(k): [int(p) for p in v] for k, v in json.load(open(self.run / "mile_places.json")).items()}
        mp = self.run / "milestones.json"
        if mp.exists():
            self.miles = unique_ids(by_name({tuple(k.split("|", 1)): int(v) for k, v in json.load(open(mp)).items()}, self.run / "rubrics", self.canon))
            json.dump({f"{k[0]}|{k[1]}": v for k, v in self.miles.items()}, open(mp, "w"), indent=1)
        hp = self.run / "mile_hist.json"
        if hp.exists():
            self.mile_hist = [(int(x[0]), float(x[1]), int(x[2]) if len(x) > 2 else -1) for x in json.load(open(hp))][-96:]
        elif a.bar_from and Path(a.bar_from).exists():
            rows = [json.loads(x) for x in open(a.bar_from) if x.strip()]
            self.mile_hist = [(int(r["mile"]), float(smooth3(r["progress"]).max()), int(r.get("held", -1))) for r in rows if r.get("kind") == "review" and int(r.get("mile", -1)) >= 0
                              and len(r.get("progress") or []) >= 3][-96:]
        self.cur_mile = self.vote(h=0)
        if (self.run / "rubrics" / "stars0.json").exists():
            for (st, nm), mid in self.miles.items():
                self.name_mile(mid, st, nm, 0)
        self.regroup()

    def bias(self):
        named = [m for m in self.combos[-32:] if m]
        if not named:
            return np.zeros(NB, bool)
        share = np.mean([[any(c >> j & 1 for q in m for c in q) for j in range(NB)] for m in named], 0)
        return share >= 0.25

    def book(self, h, names=()):
        from couch.agent.judge import GAME_RUBRIC, game_rubric_prompt
        if h in self.notes:
            return self.notes[h]
        p = self.run / "rubrics" / f"stars{h}.json"
        if p.exists():
            self.notes[h] = json.load(open(p))["stars"]
            return self.notes[h]
        f = self.asks.get(h)
        if f is None:
            names = list(names) or sorted({q for i, v in self.held_names.items() if int(self.held(i)) == h for q in v})
            self.asks[h] = self.s2.ask(game_rubric_prompt(self.brief, h, fine=True, names=names), [], schema=GAME_RUBRIC, key=f"rubric{h}")
        elif f.done():
            ans = f.result() or {}
            del self.asks[h]
            if ans.get("stars"):
                json.dump(ans, open(p, "w"), indent=1)
                self.notes[h] = ans["stars"]
                return self.notes[h]
        return None

    def mile_places(self):
        return self.places_of(self.cur_mile)

    def places_of(self, m):
        return set(self.place_order(m))

    def place_order(self, m):
        return list(dict.fromkeys(list(self.mplace.get(int(m), [])) + [q for mm, q in reversed(self.place_hist) if mm == m]))

    def mkey(self, m):
        return next((k for k, v in self.miles.items() if v == m), None)

    def mile_id(self, star, name, held):
        key = (self.canon(star), key_of(name))
        if not key[1] or not key[0]:
            return -1
        if key not in self.miles:
            self.miles[key] = max(self.miles.values(), default=-1) + 1
            json.dump({f"{k[0]}|{k[1]}": v for k, v in self.miles.items()}, open(self.run / "milestones.json", "w"), indent=1)
        m = self.miles[key]
        if m not in self.mile_text:
            self.name_mile(m, key[0], name, held)
        return m

    def after(self, m, held, most=1):
        k = self.mkey(m)
        if k is None or m not in self.mile_text:
            return []
        return [q for q in (self.mile_id(k[0], n, held) for n, _ in self.ladder(m, held, most + 1)[1:]) if q >= 0]

    def later(self, a, b, held):
        ka, kb = self.mkey(a), self.mkey(b)
        if ka is None or kb is None or ka[0] != kb[0] or a not in self.mile_text:
            return False
        return kb[1] in [key_of(n) for n, _ in self.ladder(a, held, 99)[1:]]

    def held_now(self):
        return collections.Counter(int(self.held(i)) for i in range(self.lives.n)).most_common(1)[0][0]

    def upcoming(self, most=3):
        return self.after(self.cur_mile, self.held_now(), most) if self.cur_mile >= 0 else []

    def aheads(self):
        return (self.bm_life == self.lives.lid) & (self.bm_done >= 0)

    def body_miles(self):
        base = np.array([self.own_miles.get(i, self.cur_mile) for i in range(self.lives.n)])
        return np.where(self.aheads(), np.where(self.bm >= 0, self.bm, self.bm_done), base)

    def tasks(self):
        return np.array([self.task_id(self.mile_text.get(m, ("",))[0]) for m in self.body_miles().tolist()], np.int64)

    def task_id(self, name):
        k = self.canon(name)
        return self.task_ids.get(k, -1) if k else -1

    def canon(self, name):
        k = star_key(name)
        if not k:
            return ""
        known = next((q for q in self.task_ids if same_star(q, k)), None)
        if known is None and len(self.task_ids) < NTASK:
            self.task_ids[k] = len(self.task_ids)
            json.dump(self.task_ids, open(self.run / "task_ids.json", "w"), indent=1)
            known = k
        return known or k

    def star_of(self, letter, plan):
        j = ord((str(letter or "?").strip().upper() or "?")[0]) - 65
        return self.canon(plan[j].get("star")) if 0 <= j < len(plan) else ""

    def plan_for(self, i, h):
        mine = self.held_names.get(int(i), [])
        rub = self.book(h, mine)
        if rub is None:
            return None
        return [x for x in rub if not any(same_star(x.get("star"), q) for q in mine)] or rub

    def took(self, i):
        name = self.canon(self.mile_text.get(int(self.body_miles()[i]), ("",))[0])
        if name and not any(same_star(name, q) for q in self.held_names.setdefault(int(i), [])):
            self.held_names[int(i)].append(name)
            json.dump({str(k): v for k, v in self.held_names.items()}, open(self.saves / "held.json", "w"), indent=1)
            self.regroup()

    def unheld(self, i, k):
        v = self.held_names.get(int(i), [])
        if len(v) <= k:
            return 0
        self.held_names[int(i)] = v[:k]
        json.dump({str(q): w for q, w in self.held_names.items()}, open(self.saves / "held.json", "w"), indent=1)
        self.regroup()
        return len(v) - k

    def step_done(self, i, life, c, ans):
        k = self.mkey(c["mile"])
        dm = self.mile_id(k[0], ans.get("milestone"), c["held"]) if k else -1
        if dm < 0 or life != int(self.lives.lid[i]) or (self.aheads()[i] and not self.later(int(self.bm_done[i]), dm, c["held"])):
            return dm
        nxt = self.after(dm, c["held"])
        self.bm[i], self.bm_done[i], self.bm_life[i], self.t_live[i] = nxt[0] if nxt else -1, dm, life, 0.0
        self.moved_on.append(int(i))
        self.t_tour = min(self.t_tour, time.time() + 5.0)
        self.stats["moved_on"] = self.stats.get("moved_on", 0) + 1
        jsonl(self.run / "judge.jsonl", {"kind": "moved_on", "body": int(i), "life": int(life), "done": int(dm), "next": int(self.bm[i])})
        return dm

    def at_place(self, q, most=24, need=2):
        order = self.place_order(q)[:1]
        out = []
        for p in order:
            best = {}
            for t in sorted(self.plc, reverse=True):
                if t not in self.jpg or t not in self.lid:
                    continue
                for i in np.flatnonzero(self.plc[t] == p):
                    key, v = (int(i), int(self.lid[t][i])), 5.0 * float(self.phit[t][i]) if t in self.phit else 0.0
                    cf = float(self.pcf[t][i]) if t in self.pcf else 0.0
                    if all((c["body"], c["life"]) != key for c in out) and (key not in best or cf > best[key][2]):
                        best[key] = (v, t, cf)
            out += [{"body": b, "life": lf, "tick": int(t), "row": int(t + self.off), "v": float(v), "mile": int(q), "place": int(p), "jpg": self.jpg[t][b].result()}
                    for (b, lf), (v, t, cf) in sorted(best.items(), key=lambda kv: -kv[1][1])[:most - len(out)]]
            if len(out) >= need:
                break
        return out

    def plan_places(self):
        if self.pfut is not None:
            fut, ms = self.pfut
            if not fut.done():
                return
            self.pfut = None
            try:
                ans = fut.result() or {}
            except Exception:
                ans = {}
            for s in ans.get("steps") or []:
                if isinstance(s, dict) and isinstance(s.get("n"), int) and 1 <= s["n"] <= len(ms):
                    ps = [p for p in s.get("places") or [] if isinstance(p, int) and 0 <= p < len(self.places.canon)][:3]
                    if ps:
                        self.mplace[ms[s["n"] - 1]] = ps
            json.dump({str(k): v for k, v in self.mplace.items()}, open(self.run / "mile_places.json", "w"))
            return
        if self.places is None or not self.places.canon or self.s2 is None or time.time() < self.t_plan or self.cur_mile not in self.mile_text:
            return
        ms = [m for m in self.upcoming() if m not in self.mplace and m in self.mile_text]
        if not ms:
            return
        self.t_plan = time.time() + 600.0
        star, name, _ = self.mile_text[self.cur_mile]
        text = ("What the game's manual and its own screens tell a player:\n" + self.brief + f"\nAn agent learning to play this game from its own experience is going for the star \"{star}\". "
                f"It works on the milestone \"{name}\" now; after it come: " + "; ".join(f"{j + 1}. {self.mile_text[m][1]}: {self.mile_text[m][2]}" for j, m in enumerate(ms)) +
                ". The places of this game it has named in its own play (index: name): " + "; ".join(f"{j}: {c}" for j, c in enumerate(self.places.canon)) + ". For each of those later "
                "milestones, which one to three of these places are where Mario must be to make its move? Answer with JSON {\"steps\": [{\"n\": <milestone number>, \"places\": "
                "[<place index>, ...]}, ...]}.")
        self.pfut = (self.s2.ask(text, [], schema=PLAN, key=f"plan{self.stats.get('plans', 0):03d}"), ms)
        self.stats["plans"] = self.stats.get("plans", 0) + 1

    def codes(self, m):
        cnt = collections.Counter(c for cs in self.mile_codes.get(m, [])[-16:] for c in cs)
        return [c for c, _ in cnt.most_common(4)]

    @staticmethod
    def frames_for(ks, k, tries, span=30):
        if not ks:
            return []
        even = lambda q, m: [q[s] for s in sorted(set(np.linspace(0, len(q) - 1, m).round().astype(int).tolist()))] if q and m > 0 else []
        near = [t for t in ks if any(0 <= t - s <= span for s in tries)]
        if not near:
            return even(ks, k)
        m = min(k // 2, len(near))
        return sorted(set(even(ks, k - m)) | set(even(near, m)))

    def candidate(self, i, life, k, row, v, mile):
        f, ring = self.jpg.get(k), self.ring
        if f is None or mile < 0 or v <= 0 or not (ring.lo() <= row < ring.t) or not ring.lit[row % ring.c, i]:
            return
        self.cands = (self.cands + [{"body": int(i), "life": int(life), "tick": int(k), "row": int(row), "v": float(v), "mile": int(mile), "jpg": f[i].result()}])[-int(getattr(self.a, "goal_pool", 96)):]

    def name_mile(self, mid, star, name, held):
        sname = star
        for st in (self.book(held) or []) + [x for v in self.notes.values() for x in v]:
            if same_star(st.get("star"), sname):
                looks = next((m.get("looks", "") for m in st.get("milestones", []) if key_of(m.get("name")) == key_of(name)), "")
                self.mile_text[mid] = (st.get("star", ""), str(name), looks)
                return

    def tournament(self):
        import cv2
        from couch.agent.judge import life_sheets
        self.t_tour = time.time() + float(getattr(self.a, "goal_every", 240.0))
        need, later = int(getattr(self.a, "goal_min", 6)), self.upcoming(99)
        need_l = min(need, 2)
        mine_bm = {int(self.bm[i]) for i in np.flatnonzero(self.aheads()) if self.bm[i] >= 0}
        own = lambda q: [c for c in self.cands if c["mile"] == q]
        pools = {}
        for q in dict.fromkeys(sorted(mine_bm) + sorted({int(m) for m in self.own_miles.values() if m >= 0 and m != self.cur_mile}) + self.upcoming()):
            if q in self.mile_text:
                at = self.at_place(q)
                pools[q] = at if len(at) >= 2 else own(q) + at
        cnt = collections.Counter(c["mile"] for c in self.cands if c["mile"] in self.mile_text)
        ok = [q for q, k in cnt.items() if k >= need and q not in later]
        lvl = lambda q: float(np.median([c["v"] for c in self.cands if c["mile"] == q]))
        mine = self.star_miles()
        low = (lambda q: lvl(q) < 0.5 * lvl(self.cur_mile)) if self.cur_mile in cnt else (lambda q: False)
        steps = [q for q in ok if q != self.cur_mile and (not mine or q in mine or low(q)) and (self.cur_mile not in cnt or lvl(q) < 0.75 * lvl(self.cur_mile))]
        rest = [q for q, p in pools.items() if len(p) >= need_l and q != self.cur_mile]
        rest += [q for q in steps if q not in rest]
        urgent = [q for q in rest if q in mine_bm and time.time() - self.tour_t.get(q, 0.0) >= 60.0]
        if urgent:
            m = urgent[0]
        elif self.cur_mile in ok and (self.last_tour != self.cur_mile or not rest):
            m = self.cur_mile
        elif rest:
            m = min(rest, key=lambda q: self.tour_t.get(q, 0.0))
        else:
            return
        self.last_tour, self.tour_t[m] = m, time.time()
        pool = sorted(pools.get(m) or own(m), key=lambda c: -c["v"])
        seen, pick = set(), []
        for c in pool:
            if (c["body"], c["life"]) not in seen:
                seen.add((c["body"], c["life"]))
                pick.append(c)
        pick += [c for c in pool if all(c is not q for q in pick)]
        pick = pick[:int(getattr(self.a, "goal_k", 24))]
        star, name, looks = self.mile_text[m]
        first = self.mile_text[self.cur_mile][1] if m in later and self.cur_mile in self.mile_text else None
        what = (f"Its next milestone is \"{name}\"" + (f": {looks}" if looks else "") + "\n") if first is None else (
                f"It works on the milestone \"{first}\" now, and a later milestone on the way is \"{name}\"" + (f": {looks}" if looks else "") + ". These moments may show the world as "
                "it is before the milestones that come first are done.\n")
        imgs = life_sheets([cv2.imdecode(c["jpg"], cv2.IMREAD_COLOR)[..., ::-1] for c in pick], [f"#{n + 1}" for n in range(len(pick))])
        text = ("What the game's manual and its own screens tell a player:\n" + self.brief + "\n"
                f"An agent learning to play this game from its own experience is going for the star \"{star}\". " + what +
                f"The images show {len(pick)} moments from the agent's own recent lives, each labelled with its number. Which of them show Mario closest to where he must be to "
                "make the move this milestone needs - where a player would stand to make it? Judge by where Mario is next to the thing the move is made on or at, not by the "
                "camera angle or by what happened before." + (" Pick only moments that show Mario at that place itself, within a few steps of where the move is made - a moment "
                                                              "where it is only in view, or where Mario is somewhere else nearby, does not count; give an empty list if none does."
                                                              if first is not None else "") +
                " Answer with JSON {\"best\": [<one to four moment numbers, best first>]}.")
        key = f"g{self.stats['tours']:03d}"
        if self.stats["tours"] < 2:
            for s_, im in enumerate(imgs):
                cv2.imwrite(str(self.run / "judge_sheets" / f"{key}_{s_}.jpg"), im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
        self.tour = {"key": key, "mile": m, "pick": pick, "fut": self.s2.ask(text, imgs, schema=TOUR, key=key, scale=1)}
        self.stats["tours"] += 1

    def crown(self):
        q, self.tour = self.tour, None
        ans = q["fut"].result() or {}
        best = list(dict.fromkeys(int(b) for b in ans.get("best") or [] if isinstance(b, (int, float)) and 1 <= int(b) <= len(q["pick"])))[:4]
        won = [q["pick"][b - 1] for b in best]
        self.goals_out.append((q["mile"], [(c["body"], c["row"], c["v"], c.get("place", -1)) for c in won]))
        self.stats["tour_won"] += len(won)
        self.stats["tour_empty"] = self.stats.get("tour_empty", 0) + (not won)
        jsonl(self.run / "judge.jsonl", {"key": q["key"], "kind": "goal", "mile": q["mile"], "cands": [[c["body"], c["tick"], round(c["v"], 1)] for c in q["pick"]], "best": best})

    def milestone(self, star, name, peak=0.0, h=-1):
        key = (self.canon(star), key_of(name))
        if not key[1] or not key[0]:
            return self.cur_mile
        if key not in self.miles:
            self.miles[key] = max(self.miles.values(), default=-1) + 1
            json.dump({f"{k[0]}|{k[1]}": v for k, v in self.miles.items()}, open(self.run / "milestones.json", "w"), indent=1)
        mid = self.miles[key]
        self.mile_hist = (self.mile_hist + [(mid, max(float(peak), 0.0), int(h))])[-96:]
        json.dump(self.mile_hist, open(self.run / "mile_hist.json", "w"))
        self.cur_mile = self.vote(h=0)
        self.regroup()
        return mid

    def rank(self, m):
        key = next((k for k, v in self.miles.items() if v == m), None)
        p = self.run / "rubrics" / "stars0.json"
        if key is None or not p.exists():
            return key, -1
        sname = key[0]
        for st in (self.notes.get(0) or json.load(open(p)).get("stars", [])) + [x for v in self.notes.values() for x in v]:
            if same_star(st.get("star"), sname):
                return key, next((q for q, x in enumerate(st.get("milestones", [])) if key_of(x.get("name")) == key_of(key[1])), -1)
        return key, -1

    def star_miles(self, m=None):
        m = self.cur_mile if m is None else m
        st = self.rank(m)[0] if m >= 0 else None
        return {v for k, v in self.miles.items() if st is not None and k[0] == st[0]}

    def vote(self, need=3, skip=(), h=None):
        star_of = lambda m: (self.rank(m)[0] or ("?",))[0]
        hist = [(m, q) for m, q, *e in self.mile_hist if (h is None or not e or e[0] < 0 or e[0] == h) and not any(same_star(star_of(m), s) for s in skip)][-24:]
        if not hist:
            return -1
        star = collections.Counter()
        for m, q in hist:
            star[star_of(m)] += (1.0 + q) ** 2
        s = max(star, key=star.get)
        cnt, wt = collections.Counter(), collections.Counter()
        for m, q in hist:
            if star_of(m) == s:
                cnt[m] += 1
                wt[m] += (1.0 + q) ** 2
        ok = [m for m, k in cnt.items() if k >= need or wt[m] >= 0.25 * sum(wt.values())] or list(cnt)
        return max(ok, key=lambda m: (self.rank(m)[1], wt[m]))

    def regroup(self):
        sets = {int(i): tuple(sorted(v)) for i, v in self.held_names.items() if v and 0 <= int(i) < self.lives.n}
        votes = {k: self.vote(skip=k, h=len(k)) for k in set(sets.values())}
        self.own_miles = {i: votes[k] for i, k in sets.items()}

    @staticmethod
    def enc(f):
        import cv2
        return cv2.imencode(".jpg", np.ascontiguousarray(cv2.resize(f, (256, 192), interpolation=cv2.INTER_AREA)[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 85])[1]

    def frame(self, k, i):
        import cv2
        return cv2.imdecode(self.jpg[k][i].result(), cv2.IMREAD_COLOR)[..., ::-1]

    @staticmethod
    def raw(f):
        import cv2
        return cv2.imencode(".jpg", np.ascontiguousarray(f[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 90])[1]

    def anchor(self, i, t, kind, near=0.0):
        a, life = self.anchors.get(i), int(self.lives.lid[i])
        if a is not None and (a["life"] != life or t - a["last"] > 20 or t - a["first"] > 40):
            self.clip(i, self.anchors.pop(i))
            a = None
        if a is None:
            self.anchors[i] = {"first": int(t), "last": int(t), "kind": int(kind), "life": life, "near": float(near), "mile": int(self.body_miles()[i])}
        else:
            a["last"], a["kind"], a["near"] = int(t), max(a["kind"], int(kind)), max(a["near"], float(near))

    def lift(self, i, v, kind=1):
        a = self.anchors.get(int(i))
        if a is not None and a["life"] == int(self.lives.lid[i]):
            a["kind"], a["ev"] = max(a["kind"], int(kind)), max(a.get("ev", 0.0), float(v))

    def clog(self, c, what, **kw):
        jsonl(self.run / "clips.jsonl", {"what": what, "body": c["body"], "life": c["life"], "first": c["first"], "last": c["last"], "kind": c["kind"], "near": round(float(c["near"]), 3),
                                         "mile": c["mile"]} | kw)

    def clip(self, i, a):
        own = [(k, f) for k, lf, f in self.clipbuf[i] if lf == a["life"]]
        buf = [(k, f) for k, f in own if a["first"] - 10 <= k <= a["last"] + 30]
        ctx = [(k, f) for k, f in own if a["first"] - 40 <= k <= a["first"] - 20][:1]
        if len(buf) < 6 or a["mile"] not in self.mile_text:
            self.stats["check_dropped"] += 1
            self.clog(a | {"body": int(i)}, "dropped", why="frames" if len(buf) < 6 else "milestone")
            return
        m = int(self.a.check_frames)
        if len(buf) > m:
            buf = [buf[j] for j in sorted(set(np.linspace(0, len(buf) - 1, m).round().astype(int).tolist()))]
        pre = [float(v[i]) for k, v in self.phit.items() if a["first"] - 30 <= k < a["first"] and self.lid.get(k, [None] * (i + 1))[i] == a["life"]]
        post = [float(v[i]) for k, v in self.phit.items() if a["last"] <= k <= a["last"] + 30 and self.lid.get(k, [None] * (i + 1))[i] == a["life"]]
        rise = round(max(post) - float(np.mean(pre)), 3) if pre and post else None
        if a["kind"] == 0 and any(same_star(self.mile_text.get(a["mile"], ("",))[0], q) for q in self.held_names.get(int(i), [])):
            self.stats["held_skip"] = self.stats.get("held_skip", 0) + 1
            self.clog(a | {"body": int(i)}, "screened", rise=rise, why="held")
            return
        screen = getattr(self.a, "screen", 0.0)
        if screen > 0 and a["kind"] == 0 and rise is not None and rise < screen and self.rng.random() >= getattr(self.a, "audit", 0.1):
            self.stats["screened"] = self.stats.get("screened", 0) + 1
            self.clog(a | {"body": int(i)}, "screened", rise=rise)
            return
        self.cq.append({"body": int(i), "life": a["life"], "ticks": [k for k, _ in ctx + buf], "jpg": [f for _, f in ctx + buf], "first": a["first"], "last": a["last"], "kind": a["kind"],
                        "near": a["near"], "mile": a["mile"], "held": int(self.held(i)), "ctx": len(ctx), "born": time.time()})
        self.stats["clips"] += 1
        self.clog(self.cq[-1], "made", frames=len(self.cq[-1]["ticks"]), rise=rise, audit=bool(screen > 0 and a["kind"] == 0 and rise is not None and rise < screen))
        if len(self.cq) > 48:
            self.cq.sort(key=lambda c: (c["kind"], c["near"], c["born"]))
            self.stats["check_dropped"] += len(self.cq) - 40
            for c in self.cq[:-40]:
                self.clog(c, "dropped", why="queue")
            self.cq = self.cq[-40:]

    def ladder(self, m, held, most=4):
        star, name, looks = self.mile_text[m]
        for s in (self.book(held) or []) + [x for v in self.notes.values() for x in v]:
            if same_star(s.get("star"), star):
                ms = s.get("milestones", [])
                j = next((q for q, x in enumerate(ms) if key_of(x.get("name")) == key_of(name)), None)
                if j is not None:
                    return [(str(x.get("name", "")), str(x.get("looks", ""))) for x in ms[j:j + most]]
        return [(name, looks)]

    def check_text(self, c):
        star, name, _ = self.mile_text[c["mile"]]
        lad, bar = self.ladder(c["mile"], c["held"]), self.tbar.value()
        return ("What the game's manual and its own screens tell a player:\n" + self.brief + "\n"
                f"An agent learning to play this game from its own experience is going for the star \"{star}\". Its next milestones toward that star, starting with the one it works on now: "
                + "; ".join(f"{j + 1}. {n}: {lk}" for j, (n, lk) in enumerate(lad)) + "\n"
                f"The image shows {len(c['ticks'])} frames of one try by the agent at the place where it works on \"{name}\", in time order, each labelled with its number and its time in seconds "
                "from the try's first button press" + (", and frame 1 is from a little earlier, to show the world before the try" if c["ctx"] else "") + ". Look closely, frame by frame, at what "
                "Mario's move does to the world. Did this try complete one of those milestones - did the move do what the milestone needs, so that the world changed and stays changed? A move that "
                "misses, lands beside the thing it should be made on, or is cut short does not count, and neither does only getting near. If it completed none of them, say as \"other\" whether it "
                "completed a step toward some other star that changes the world and lasts - something pounded, pressed, broken, opened, freed, beaten, grabbed, thrown or collected that a star needs. "
                "Also rate every frame, as \"frames\", from 0 (the start of a life) to 100 (touching a new star) on the same scale as your reviews of whole lives" + (f" (lives that get this far "
                f"usually peak near {bar:.0f})" if bar is not None else "") + ": a frame with Mario right where the move must be made, ready to make it, gets a clearly higher number than frames with "
                "him only nearby, and a frame after the move did what the milestone needs gets a higher number still. Use one decimal place. Answer with JSON {\"frames\": [{\"n\": <frame number>, "
                "\"progress\": <0-100>}, ...], \"done\": <true or false>, \"milestone\": \"<the furthest of those milestones completed in these frames, named exactly as above, or empty>\", "
                "\"other\": <true or false>, \"frame\": <the number of the first frame that shows the step completed, or 0>, \"what\": \"<a few words: what Mario did and what changed in the "
                "world>\"}, one frames entry per frame, in order.")

    def checks(self):
        import cv2
        from couch.agent.judge import life_sheets
        for c in [c for c in self.checking if c["fut"].done()]:
            self.checking.remove(c)
            try:
                ans = c.pop("fut").result() or {}
            except Exception:
                ans = {}
            self.verdict(c, ans)
        now = time.time()
        for c in [c for c in self.cq if now - c["born"] > 180.0]:
            self.stats["check_dropped"] += 1
            self.clog(c, "dropped", why="age")
        self.cq = [c for c in self.cq if now - c["born"] <= 180.0]
        if self.s2 is None or not self.cq or len(self.checking) >= int(self.a.check_inflight) or now < self.t_check or self.stats.get("capped"):
            return
        self.cq.sort(key=lambda c: (c["kind"], c["near"], c["born"]))
        c = self.cq.pop()
        self.t_check = now + 60.0 / float(self.a.check_rate)
        t0 = c["first"]
        labels = [f"#{n + 1}  {(k - t0) / 10:+.1f}s" + (" (before)" if n < c["ctx"] else "") for n, k in enumerate(c["ticks"])]
        imgs = life_sheets([cv2.imdecode(f.result(), cv2.IMREAD_COLOR)[..., ::-1] for f in c["jpg"]], labels, cols=4, rows=4, size=(400, 300))
        c["key"] = f"c{self.stats['checks']:04d}_b{c['body']}"
        if self.stats["checks"] < 6:
            for s_, im in enumerate(imgs):
                cv2.imwrite(str(self.run / "judge_sheets" / f"{c['key']}_{s_}.jpg"), im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
        c["sheet"] = cv2.imencode(".jpg", np.ascontiguousarray(imgs[0][..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 88])[1]
        c.pop("jpg")
        self.clog(c, "checked", key=c["key"])
        c["fut"] = self.s2.ask(self.check_text(c), imgs, schema=CHECK, key=c["key"], scale=1)
        self.checking.append(c)
        self.stats["checks"] += 1

    def verdict(self, c, ans):
        from couch.agent.one import keep
        ring, off, i, life = self.ring, self.off, c["body"], c["life"]
        lad = [key_of(n) for n, _ in self.ladder(c["mile"], c["held"])]
        fr = int(ans["frame"]) if isinstance(ans.get("frame"), (int, float)) else 0
        ladder = bool(ans.get("done")) and key_of(ans.get("milestone")) in lad
        done = (ladder or bool(ans.get("other"))) and c["ctx"] < fr <= len(c["ticks"])
        target = float(self.a.check_pay) if ladder else float(self.a.event_pay)
        self.stats["check_answered"] += bool(ans)
        rows = np.arange(max(c["ticks"][c["ctx"]] + off, ring.lo()), min(c["ticks"][-1] + off, ring.t - 1) + 1)
        rows = rows[ring.lid[rows % ring.c, i] == life] if len(rows) else rows
        evr, full = self.ev_rows.setdefault((i, life), set()), self.paid_rows.setdefault((i, life), set())
        pay, rev, r_ = 0.0, 0, None
        got = sorted((int(f["n"]), float(f["progress"])) for f in ans.get("frames") or [] if isinstance(f, dict) and isinstance(f.get("n"), (int, float))
                     and isinstance(f.get("progress"), (int, float)) and 1 <= int(f["n"]) <= len(c["ticks"]))
        ks = [(int(c["ticks"][n - 1] + off), v) for n, v in got if ring.lo() <= c["ticks"][n - 1] + off < ring.t and ring.lid[(c["ticks"][n - 1] + off) % ring.c, i] == life]
        if len(ks) >= 3 and len(rows):
            self.rate(i, [r for r, _ in ks], [v for _, v in ks], rows[0], rows[-1])
            self.stats["check_rated"] = self.stats.get("check_rated", 0) + len(ks)
        if done:
            r_ = int(c["ticks"][fr - 1] + off)
            if ring.lo() <= r_ < ring.t and ring.lid[r_ % ring.c, i] == life:
                if not any(abs(r_ - q) <= 30 for q in full):
                    prov = [q for q in evr if abs(r_ - q) <= 30]
                    pay = max(0.0, target - (float(self.a.ev_pay) if prov else 0.0))
                    evr.difference_update(prov)
                    full.update(prov)
                    if pay > 0 and not ring.dead[r_ % ring.c, i] and ring.reward(r_, i, pay):
                        full.add(r_)
                    else:
                        pay = 0.0
                hit = np.arange(r_ - 2, r_ + 4)
                hit = hit[(hit >= ring.lo()) & (hit < ring.t)]
                ring.ev[hit % ring.c, i] = 2 if ladder else 1
                if len(rows):
                    ring.kw[rows % ring.c, i] = 1.0
                store = self.vault if ladder else self.res
                if store is not None:
                    self.stats["vaulted" if ladder else "kept"] = self.stats.get("vaulted" if ladder else "kept", 0) + int(keep(store, ring, r_ - 300, r_ + 120, i) > 0)
                if ladder:
                    dm = self.step_done(i, life, c, ans)
                    self.pins_out.append((i, r_ + 3, dm if dm >= 0 else c["mile"], -1))
                    if c.get("sheet") is not None:
                        (self.run / "judge_sheets" / f"{c.get('key')}_done.jpg").write_bytes(c["sheet"].tobytes())
                self.stats["check_done" if ladder else "check_other"] = self.stats.get("check_done" if ladder else "check_other", 0) + 1
                self.stats["check_paid"] += pay
            else:
                done = False
        if len(rows):
            k = rows % ring.c
            ring.ev[k[ring.ev[k, i] < 1], i] = 0
        if not done and len(rows):
            for q in [q for q in evr if rows[0] <= q <= rows[-1]]:
                if ring.lo() <= q < ring.t:
                    ring.reward(q, i, -float(self.a.ev_pay))
                evr.discard(q)
                rev += 1
            self.stats["check_reverted"] += rev
        jsonl(self.run / "judge.jsonl", {"key": c.get("key"), "kind": "check", "body": i, "life": life, "ticks": c["ticks"], "ctx": c["ctx"], "first": c["first"], "last": c["last"],
                                         "anchor": c["kind"], "near": round(c["near"], 3), "mile": c["mile"], "row_off": off, "done": done, "ladder": ladder, "answer": ans, "row": r_, "paid": round(pay, 3),
                                         "reverted": rev})

    def tick(self, t, frames, place=None, phi=None, conf=None):
        if t % 2 == 0:
            for i, f in enumerate(frames):
                self.clipbuf[i].append((int(t), int(self.lives.lid[i]), self.pool.submit(self.raw, np.array(f))))
        if t % ZT == 0:
            self.jpg[t] = [self.pool.submit(self.enc, np.array(f)) for f in frames]
            self.lid[t] = self.lives.lid.copy()
            if place is not None:
                self.plc[t] = np.asarray(place).copy()
            if phi is not None:
                self.phit[t] = np.asarray(phi, np.float32).copy()
            if conf is not None:
                self.pcf[t] = np.asarray(conf, np.float32).copy()
        for i in np.flatnonzero(self.lives.lid != self.cur):
            if self.cur[i] >= 0:
                why = self.lives.spans.get((int(i), int(self.cur[i])), (0, 0, 0, ""))[3]
                self.queue.append((int(i), int(self.cur[i]), int(self.born[i]), int(t - 1), max(0, int(self.held(i)) - (why == "star"))))
            self.cur[i], self.born[i] = self.lives.lid[i], t
        old = t - 10 * self.a.judge_keep
        for k in [k for k in self.jpg if k < old]:
            self.jpg.pop(k)
            self.lid.pop(k, None)
            self.plc.pop(k, None)
            self.phit.pop(k, None)
            self.pcf.pop(k, None)
        for q in [q for q in self.mtry if q not in self.lives.spans and q[1] < self.lives.lid[q[0]] - 64]:
            self.mtry.pop(q)
        for q in [q for q in self.ptry if q[1] < self.lives.lid[q[0]] - 64]:
            self.ptry.pop(q)
        for q in [q for q in self.paid_rows if q[1] < self.lives.lid[q[0]] - 64]:
            self.paid_rows.pop(q)
        for q in [q for q in self.ev_rows if q[1] < self.lives.lid[q[0]] - 64]:
            self.ev_rows.pop(q)

    def ticks(self, i, life, lo, hi):
        return [k for k in range(lo - lo % ZT, hi + 1, ZT) if k >= lo and k in self.lid and self.lid[k][i] == life]

    def step(self, t, off):
        self.off = off
        for i in [i for i, a in self.anchors.items() if t - a["last"] >= 30 or a["life"] != int(self.lives.lid[i])]:
            self.clip(i, self.anchors.pop(i))
        self.checks()
        if getattr(self.s2, "capped", False):
            self.stats["capped"] = True
        if self.pending and all(p["fut"].done() for p in self.pending):
            self.collect()
        if not self.pending and time.time() >= self.t_next and not self.stats.get("capped"):
            self.reviews(off)
            self.t_next = time.time() + self.a.judge_every
        if self.tour is not None and self.tour["fut"].done():
            self.crown()
        if self.tour is None and time.time() >= self.t_tour and not self.stats.get("capped"):
            self.tournament()
        self.live_step(t, off)
        if not self.stats.get("capped"):
            self.plan_places()
        if self.places is not None:
            self.places.step(self.s2, self.ring)

    def unpaid(self, q, off):
        span = self.lives.spans.get((q[0], q[1]))
        if span is not None:
            self.judged(q[0], span[0] + off, span[1] + off - 1, 0.0, [], star=span[3] == "star")

    def reviews(self, off):
        import cv2
        from couch.agent.judge import EVENTS, game_review_prompt, life_sheets
        lo = min(self.jpg) if self.jpg else 0
        for q in [q for q in self.queue if q[2] < lo]:
            self.unpaid(q, off)
        self.queue = [q for q in self.queue if q[2] >= lo]
        cand = [q for q in self.queue if q[3] - q[2] >= 10 * self.a.min_life]
        if not cand:
            return
        hot, nov, pick = pick_reviews(cand, self.lives.spans, self.a.judge_review, self.own, self.rng)
        self.stats["picked_claim"] = self.stats.get("picked_claim", 0) + len(hot)
        self.stats["picked_new"] = self.stats.get("picked_new", 0) + len(nov)
        sent = 0
        for q in pick:
            i, life, born, end, h = q
            rub = self.plan_for(i, h)
            if rub is None:
                continue
            self.queue.remove(q)
            ks = self.ticks(i, life, born, end)
            if len(ks) < 8:
                self.unpaid(q, off)
                continue
            sent += 1
            secs = (end - born) // 10
            kk = self.frames_for(ks, int(min(self.a.judge_frames, max(8, secs))), self.ptry.get((i, life), []))
            imgs = life_sheets([self.frame(k, i) for k in kk], [f"#{n + 1}  t={(k - born) // 10}s" for n, k in enumerate(kk)])
            key = f"v{self.stats['rounds']:03d}_{len(self.pending):02d}_b{i}"
            if self.stats["rounds"] < 2:
                for s_, im in enumerate(imgs):
                    cv2.imwrite(str(self.run / "judge_sheets" / f"{key}_{s_}.jpg"), im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
            note = self.note(i, life) if self.note is not None else ""
            tried = (" In this life the agent also practised at one spot of its frontier, trying a move there again and again. Over all its lives it has tried these "
                     "moves at that spot (tries, and the best pay that followed a try - the agent pays itself for new progress and for steps a star needs): " + note + ".") if note else ""
            text = game_review_prompt(self.brief, h, len(kk), secs, rub, True).rsplit(" Answer with JSON:", 1)[0] + tried + EVENTS.replace("in the stretch", "in this life") + self.advice_text(bool(note))
            self.pending.append({"key": key, "kind": "review", "body": i, "life": life, "born": born, "end": end, "ticks": kk, "row_off": off, "held": h, "plan": rub,
                                 "fut": self.s2.ask(text, imgs, schema=self.schema, key=key, scale=1)})
        self.stats["rounds"] += 1
        self.stats["asked"] += sent

    def advice_text(self, noted):
        canon = self.places.canon if self.places is not None else []
        where = ("; ".join(f"{j}: {c}" for j, c in enumerate(canon)) + "; -1: none of these") if canon else "-1: no list yet"
        return (" Also give, as \"buttons\", one to four controller button combinations for the next move that would get nearer the star nearest to being won"
                + (" - moves it has not tried enough at that spot, or the ones that paid" if noted else "") + ", using only "
                "these button names: " + ", ".join(BUTTONS[:NB]) + "; join buttons pressed together with \"+\" (for example \"A\", \"A+Z\", \"B\") and the steps of a move made of "
                "several presses in a row with \" then \" (for example \"A then Z\"). Say also which star you would go for next, as \"star\" (its letter in your list above); the name "
                "of its next milestone - the next step this agent has not done yet - as \"milestone\"; the numbers of one to four frames of this recording that show where Mario "
                "should be when he makes that move, as \"at\"; as \"still\" whether he should hold the stick still (no direction) while pressing the buttons; and as \"place\" the place "
                "where that move must be made, whether or not this recording reaches it, as the index of one of these places: " + where + ". Answer with JSON: "
                "{\"frames\": [{\"n\": <frame number>, \"place\": \"<a few words>\", \"progress\": <0-100>}, ...], \"buttons\": [\"<combination>\", ...], \"events\": [{\"n\": <frame number>, "
                "\"what\": \"<a few words>\"}, ...], \"star\": \"<letter>\", \"milestone\": \"<name>\", \"at\": [<frame number>, ...], \"still\": <true or false>, \"place\": <index>}, one "
                "frames entry per frame, in order.")

    def live_step(self, t, off):
        from couch.agent.judge import EVENTS, game_review_prompt, life_sheets
        for i in [i for i, q in self.live.items() if q["fut"].done()]:
            q = self.live.pop(i)
            try:
                ans = q.pop("fut").result() or {}
            except Exception:
                ans = {}
            self.live_answer(q, ans)
        if self.s2 is None or self.stats.get("capped"):
            return
        now = time.time()
        for i in np.flatnonzero(self.aheads()):
            i = int(i)
            m, d = int(self.bm[i]), int(self.bm_done[i])
            if i in self.live or now < self.t_live[i] or m not in self.mile_text or d not in self.mile_text:
                continue
            life, born, h = int(self.lives.lid[i]), int(self.born[i]), int(self.held(i))
            ks = self.ticks(i, life, max(born, t - int(10 * float(getattr(self.a, "live_span", 90.0)))), t)
            rub = self.plan_for(i, h)
            if len(ks) < 8 or rub is None:
                continue
            kk = [ks[j] for j in sorted(set(np.linspace(0, len(ks) - 1, int(getattr(self.a, "live_frames", 24))).round().astype(int).tolist()))]
            imgs = life_sheets([self.frame(k, i) for k in kk], [f"#{n + 1}  t={(k - born) // 10}s" for n, k in enumerate(kk)])
            secs = (kk[-1] - kk[0]) // 10
            star, done, _ = self.mile_text[d]
            _, name, looks = self.mile_text[m]
            text = (game_review_prompt(self.brief, h, len(kk), secs, rub, True).rsplit(" Answer with JSON:", 1)[0] + f" This life is still going on: these frames are its last {secs} "
                    f"seconds, and the last frame is now. Earlier in this life the agent completed the milestone \"{done}\" of the star \"{star}\" - a close look at that try confirmed "
                    f"it - so the world may have changed since the life began, and its next milestone is \"{name}\"" + (f": {looks}" if looks else "") + "."
                    + EVENTS.replace("in the stretch", "in these frames") + self.advice_text(False).replace("as \"at\";", "as \"at\" - an empty list if none of these frames shows Mario at the place where that move is made;"))
            key = f"l{self.stats.get('live_asked', 0):04d}_b{i}"
            self.live[i] = {"key": key, "body": i, "life": life, "ticks": kk, "row_off": off, "mile": m, "done": d, "held": h, "plan": rub, "fut": self.s2.ask(text, imgs, schema=self.schema, key=key, scale=1)}
            self.t_live[i] = now + float(getattr(self.a, "live_every", 60.0))
            self.stats["live_asked"] = self.stats.get("live_asked", 0) + 1

    def live_answer(self, q, ans):
        i, life, off, kk, m = q["body"], q["life"], q["row_off"], q["ticks"], q["mile"]
        got = {int(f["n"]): float(f["progress"]) for f in ans.get("frames") or [] if isinstance(f, dict) and isinstance(f.get("n"), (int, float))
               and isinstance(f.get("progress"), (int, float)) and 1 <= int(f["n"]) <= len(kk)}
        ks = [(k, got[n + 1]) for n, k in enumerate(kk) if n + 1 in got]
        row = {"key": q["key"], "kind": "live", "body": i, "life": life, "ticks": kk, "row_off": off, "mile": m, "done": q["done"], "answer": ans}
        self.stats["live_answered"] = self.stats.get("live_answered", 0) + bool(ks)
        if not ks:
            jsonl(self.run / "judge.jsonl", row)
            return
        self.name(i, q, ans)
        self.rate(i, [k + off for k, _ in ks], [v for _, v in ks])
        k_ = self.mkey(q["done"])
        said = self.mile_id(k_[0], ans.get("milestone"), q["held"]) if k_ and self.star_of(ans.get("star"), q.get("plan") or []) == k_[0] else -1
        alive = self.bm_life[i] == life and int(self.lives.lid[i]) == life
        if alive and said >= 0 and said != m and self.later(m, said, q["held"]):
            m = self.bm[i] = said
        filed = said if said >= 0 else m
        still = bool(ans.get("still")) or says_still(ans.get("buttons", []))
        codes = sorted({move_code(x, still) for x in combo_masks(ans.get("buttons", []), BUTTONS[:NB])})
        if codes:
            self.mile_codes[filed] = (self.mile_codes.get(filed, []) + [codes])[-16:]
        plc = ans.get("place")
        if isinstance(plc, int) and self.places is not None and 0 <= plc < len(self.places.canon):
            self.mplace[filed] = list(dict.fromkeys(self.mplace.get(filed, []) + [plc]))[:3]
        at = sorted({int(x) for x in ans.get("at") or [] if isinstance(x, (int, float)) and 1 <= int(x) <= len(kk)})[:4]
        kp = int(np.argmax(smooth3([v for _, v in ks])))
        picks = {int(kk[x - 1]): got.get(x, float(ks[kp][1])) for x in at}
        for k, v in ({int(ks[kp][0]): float(ks[kp][1])} | picks).items():
            self.candidate(i, life, k, k + off, v, m)
        if alive and picks:
            self.goals_now.append((i, life, sorted(((k + off, v) for k, v in picks.items()), key=lambda kv: -kv[1]), m, codes))
        jsonl(self.run / "judge.jsonl", row | {"progress": [round(v, 1) for _, v in ks], "at": at, "said": said, "codes": codes, "goals": len(picks) if alive else 0})

    def rate(self, i, rows, vals, lo=None, hi=None):
        ring = self.ring
        for r_, v in zip(rows, vals):
            if ring.lo() <= r_ < ring.t:
                ring.rt[r_ % ring.c, i] = np.float16(v)
                self.stats["rated_rows"] += 1
        self.rated.append((int(i), [int(r) for r in rows], [float(v) for v in vals]))
        if lo is None:
            return
        lo, hi = max(int(lo), ring.lo()), min(int(hi), ring.t - 1)
        keep_ = [(int(r_) - lo, float(v)) for r_, v in zip(rows, vals) if lo <= r_ <= hi]
        if hi <= lo or not keep_:
            return
        k = np.arange(lo, hi + 1) % ring.c
        pos, val = spread([q[0] for q in keep_], [q[1] for q in keep_], ring.lit[k, i], ring.lid[k, i])
        ring.rt[k[pos], i] = val.astype(np.float16)
        self.stats["filled_rows"] += len(pos)

    def name(self, i, p, ans, near=25):
        if self.places is None:
            return
        tk, off = p["ticks"], p["row_off"]
        for fr in ans.get("frames", []) or []:
            if isinstance(fr, dict) and isinstance(fr.get("n"), (int, float)) and "place" in fr and 1 <= int(fr["n"]) <= len(tk):
                n_ = int(fr["n"]) - 1
                k = tk[n_]
                lo = max(k - near, (tk[n_ - 1] + k) // 2 + 1) if n_ > 0 else k - near
                hi = min(k + near, (k + tk[n_ + 1]) // 2) if n_ + 1 < len(tk) else k + near
                self.places.add(i, k + off, str(fr["place"]), self.ring, lo + off, hi + off)

    def judged(self, i, lo, hi, total, rows, star=False, events=0):
        from couch.agent.one import keep
        self.ring.judge(lo, hi, i)
        self.stats["judged"] += 1
        self.pays = (self.pays + [float(total)])[-200:]
        if self.vault is not None and star:
            ev_rows = sorted({int(r) for r in rows}) or [hi]
            for r0 in ev_rows[:4]:
                m = keep(self.vault, self.ring, max(lo, r0 - 300), min(hi, r0 + 120), i)
                self.stats["vaulted"] = self.stats.get("vaulted", 0) + int(m > 0)
        if self.res is None:
            return
        cut = np.percentile(self.pays, 80) if len(self.pays) >= 20 else np.inf
        if star or events or (total > 0 and total >= cut):
            rows = sorted(int(r) for r in rows)
            r0, r1 = (rows[0], rows[-1]) if rows else (hi, hi)
            m = keep(self.res, self.ring, max(lo, r0 - 600), min(hi, r1 + 100), i)
            self.stats["kept"] = self.stats.get("kept", 0) + int(m > 0)
            self.stats["kept_rows"] = self.stats.get("kept_rows", 0) + m

    def events(self, i, p, ans, wide, dense=False):
        ring, off = self.ring, p["row_off"]
        evs = sorted({int(e["n"]) for e in ans.get("events") or [] if isinstance(e, dict) and isinstance(e.get("n"), (int, float)) and 1 <= int(e["n"]) <= len(p["ticks"])})
        if dense:
            k = np.arange(max(int(p["lo"]), ring.lo()), min(int(p["hi"]), ring.t - 1) + 1) % ring.c
            k = k[ring.lit[k, i] & (ring.ev[k, i] < 1)]
            ring.ev[k, i] = 0
        for k in p["ticks"]:
            r_ = k + off
            if ring.lo() <= r_ < ring.t and ring.ev[r_ % ring.c, i] < 1:
                ring.ev[r_ % ring.c, i] = 0
        done = self.paid_rows.setdefault((int(i), int(p["life"])), set())
        evr = self.ev_rows.setdefault((int(i), int(p["life"])), set())
        paid, named = [], []
        for n_ in evs[:self.a.events_max]:
            r_ = p["ticks"][n_ - 1] + off
            named.append(int(r_))
            for d in range(-wide, wide + 1):
                if ring.lo() <= r_ + d < ring.t:
                    ring.ev[(r_ + d) % ring.c, i] = 1
            seen = [q for q in evr if abs(r_ - q) <= 30]
            if seen:
                evr.difference_update(seen)
                done.update(seen)
                continue
            if any(abs(r_ - q) <= 30 for q in done):
                continue
            if self.a.event_pay > 0 and ring.lo() <= r_ < ring.t and not ring.dead[r_ % ring.c, i] and ring.reward(r_, i, self.a.event_pay):
                paid.append(int(r_))
                done.add(int(r_))
        self.stats["ev_labelled"] = self.stats.get("ev_labelled", 0) + len(p["ticks"])
        self.stats["events"] = self.stats.get("events", 0) + len(paid)
        return paid, named

    def collect(self):
        ring, zooms = self.ring, []
        for p in self.pending:
            ans = p.pop("fut").result() or {}
            got = {int(f["n"]): float(f["progress"]) for f in ans.get("frames", []) if isinstance(f, dict) and "n" in f and "progress" in f}
            ks = [(k, got[n + 1]) for n, k in enumerate(p["ticks"]) if n + 1 in got]
            i = int(p["body"])
            row = {k: v for k, v in p.items() if k not in ("ticks", "coarse")} | {"frames": len(p["ticks"]), "answered": len(got), "progress": [round(v, 1) for _, v in ks],
                                                                                 "tk": [int(k) for k, _ in ks]}
            self.name(i, p, ans)
            if p["kind"] == "zoom":
                self.stats["zoomed"] += bool(got)
                self.rate(i, [k + p["row_off"] for k, _ in ks], [v for _, v in ks], p["lo"], p["hi"])
                if ks:
                    kp = int(np.argmax(smooth3([v for _, v in ks])))
                    self.candidate(i, int(p["life"]), int(ks[kp][0]), int(ks[kp][0] + p["row_off"]), ks[kp][1], int(p.get("mile", -1)))
                res = relabel(ring, i, p["lo"], p["hi"], [k + p["row_off"] for k, _ in ks], [v for _, v in ks], p["bar"]) if len(ks) >= 4 and not self.own else None
                row["relabel"] = res
                paid, named = self.events(i, p, ans, 2, dense=True) if got else ([], [])
                row["events_paid"], row["events_named"] = paid, named
                cnew, crows = p["coarse"]
                if res:
                    cnew, crows = cnew - res["old"] + res["new"], [r_ for r_ in crows if not p["lo"] <= r_ <= p["hi"]] + res["rows"]
                self.judged(i, p["jlo"], p["jhi"], cnew + self.a.event_pay * len(paid), crows + named, star=p.get("star", False), events=len(named))
                jsonl(self.run / "judge.jsonl", row)
                continue
            self.stats["answered"] += bool(got)
            mile = -1
            if got:
                still = bool(ans.get("still")) or says_still(ans.get("buttons", []))
                self.combos.append(combo_masks(ans.get("buttons", []), BUTTONS[:NB]))
                row |= {"buttons": list(ans.get("buttons", []))[:4], "star": ans.get("star"), "milestone": ans.get("milestone"), "at": ans.get("at"), "still": still}
                codes = sorted({move_code(m, still) for m in self.combos[-1]})
                star = self.star_of(ans.get("star"), p.get("plan") or self.book(p["held"]) or [])
                mile = self.milestone(star, ans.get("milestone"), float(smooth3([v for _, v in ks]).max()) if ks else 0.0, int(p["held"])) if star else -1
                row["mile"] = mile
                if mile >= 0:
                    self.name_mile(mile, star, ans.get("milestone"), p["held"])
                    if codes:
                        self.mile_codes[mile] = (self.mile_codes.get(mile, []) + [codes])[-16:]
                plc = ans.get("place")
                if isinstance(plc, int) and self.places is not None and 0 <= plc < len(self.places.canon):
                    self.place_hist = (self.place_hist + [(mile, plc)])[-32:]
                    row["place"] = plc
                at = sorted({int(q) for q in ans.get("at") or [] if isinstance(q, (int, float)) and 1 <= int(q) <= len(p["ticks"])})[:4]
                if ks:
                    sm = smooth3([v for _, v in ks])
                    kp = int(np.argmax(sm))
                    for k, v in ({int(ks[kp][0]): float(ks[kp][1])} | {int(p["ticks"][q - 1]): got.get(q, float(ks[kp][1])) for q in at}).items():
                        self.candidate(i, int(p["life"]), k, k + p["row_off"], v, mile)
                if codes and ks:
                    rows_at = [int(p["ticks"][q - 1] + p["row_off"]) for q in at]
                    if not rows_at:
                        sm = smooth3([v for _, v in ks])
                        rows_at = [int(ks[int(np.argmax(sm))][0] + p["row_off"])]
                    self.advice.append((i, int(p["life"]), rows_at, codes, mile))
            span = self.lives.spans.get((i, int(p["life"])))
            if len(ks) >= 3 and span is not None:
                vals = np.array([v for _, v in ks], float)
                lo, hi = span[0] + p["row_off"], span[1] + p["row_off"] - 1
                self.rate(i, [k + p["row_off"] for k, _ in ks], vals, lo, hi)
                ev_paid, ev_named = self.events(i, p, ans, 3)
                row["events_paid"], row["events_named"] = ev_paid, ev_named
                bar = self.tbar.value()
                self.tbar.add(vals)
                if self.own and bar is not None:
                    sm = smooth3(vals)
                    res = {"old": 0.0, "new": round(max(0.0, float(sm.max()) - bar) / 5.0, 4), "writes": 0, "peak": round(float(sm.max()), 2), "bar": round(float(bar), 2),
                           "rows": [int(ks[int(np.argmax(sm))][0] + p["row_off"])] + ev_named}
                else:
                    res = relabel(ring, i, lo, hi, [k + p["row_off"] for k, _ in ks], vals, bar) if bar is not None else None
                row["relabel"] = res if bar is not None else {"skipped": "warm"}
                star = span[3] == "star"
                practised = (i, int(p["life"])) in self.mtry
                if res is not None:
                    self.stats["relabelled"] += 1
                    self.stats["relabel_new"] += res["new"]
                    if (res["peak"] >= bar or star or practised) and self.a.judge_zoom > 0:
                        zooms.append((res["peak"] + (1e6 if star else 0.0) + (100.0 if practised else 0.0), p | {"star": star, "coarse": (res["new"], list(res["rows"])), "mile": mile}, ks, bar, lo, hi))
                    else:
                        self.judged(i, lo, hi, res["new"], res["rows"], star=star, events=len(ev_named))
                else:
                    self.judged(i, lo, hi, 0.0, ev_named, star=star, events=len(ev_named))
            else:
                self.unpaid((i, int(p["life"])), p["row_off"])
            jsonl(self.run / "judge.jsonl", row)
        self.pending = []
        zooms.sort(key=lambda z: -z[0])
        for _, p, ks, bar, lo, hi in zooms[self.a.judge_zoom:]:
            self.judged(int(p["body"]), lo, hi, p["coarse"][0], p["coarse"][1], star=p["star"])
        for _, p, ks, bar, lo, hi in zooms[:self.a.judge_zoom]:
            self.zoom(p, ks, bar, lo, hi)

    def zoom(self, p, ks, bar, lo, hi):
        from couch.agent.judge import ZOOM_EVENTS, game_zoom_events_prompt, life_sheets
        i, life, born, end = int(p["body"]), int(p["life"]), int(p["born"]), int(p["end"])
        sm = smooth3([v for _, v in ks])
        kpk = end if p.get("star") else int(self.mtry.get((i, life), ks[int(np.argmax(sm))][0]))
        zk = self.ticks(i, life, max(born, kpk - int(10 * self.a.zoom_before)), min(end, kpk + int(10 * self.a.zoom_after)))[-96:]
        if len(zk) < 8:
            self.judged(i, lo, hi, p["coarse"][0], p["coarse"][1], star=p["star"])
            return
        zbar = max([bar] + [float(v) for (k, _), v in zip(ks, sm) if k < zk[0]])
        near = lambda k0: min(ks, key=lambda kv: abs(kv[0] - k0))[1]
        imgs = life_sheets([self.frame(k, i) for k in zk], [f"#{n + 1}  t={(k - born) / 10:.1f}s" for n, k in enumerate(zk)])
        key = f"z{self.stats['rounds']:03d}_{self.stats['zoom_asked']:04d}_b{i}"
        text = game_zoom_events_prompt(self.brief, p["held"], len(zk), (zk[-1] - zk[0]) / 10, self.plan_for(i, p["held"]) or [], near(zk[0]), near(zk[-1]))
        self.pending.append({"key": key, "kind": "zoom", "body": i, "life": life, "born": born, "end": end, "ticks": zk, "row_off": p["row_off"], "bar": zbar,
                             "lo": zk[0] + p["row_off"], "hi": zk[-1] + p["row_off"], "jlo": lo, "jhi": hi, "star": p["star"], "coarse": p["coarse"], "mile": p.get("mile", -1),
                             "fut": self.s2.ask(text, imgs, schema=ZOOM_EVENTS, key=key, scale=1)})
        self.stats["zoom_asked"] += 1

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)


def ignored(e, start, t):
    return bool(e.get("gameover")) or e.get("a", t) < start[e["body"]]


def unstick(blind, lives_seen, first, limit):
    blind = np.where(np.asarray(lives_seen) < 0, blind + 1, 0)
    stuck = (blind >= limit) & ~np.asarray(first, bool)
    return np.where(stuck, 0, blind), stuck


def plan_mask(kind, n):
    return np.full(n, kind == "all")


def frontier_tries(phis, ref, lit, busy, q, p, rng):
    if ref is None or p <= 0:
        return np.zeros(len(phis), bool)
    return np.asarray(lit, bool) & (phis >= np.quantile(ref, q)) & ~np.asarray(busy, bool) & (rng.random(len(phis)) < p)


def lost_bodies(phis, best, t_best, t, ref, lit, first, q, limit):
    up = np.asarray(lit, bool) & (phis > best)
    best, t_best = np.where(first, phis, np.where(up, phis, best)), np.where(first | up, t, t_best)
    lost = np.zeros(len(phis), bool) if ref is None else np.asarray(lit, bool) & ~np.asarray(first, bool) & (t - t_best >= limit) & (phis < np.quantile(ref, q))
    return lost, np.where(lost, phis, best), np.where(lost, t, t_best)


def arrived(goal, anchor, cos, close1, close3, pmatch, fine, wide, ahead=None, hold=None, loose=None):
    vic = (cos >= wide) | (close3 >= 0.5)
    ahead = np.zeros(len(goal), bool) if ahead is None else np.asarray(ahead, bool)
    hold = np.ones(len(goal), bool) if hold is None else np.asarray(hold, bool)
    loose = np.zeros(len(goal), bool) if loose is None else np.asarray(loose, bool)
    arrive = (goal >= 0) & ~anchor & ((cos >= fine) | (close1 >= 0.5) | (pmatch & (cos >= wide)) | ((ahead | loose) & vic))
    near = (anchor | arrive) & (vic | arrive) & hold
    return arrive, near


def learner(cfg, arrays, rarrays=None, varrays=None, dbuf=None):
    from couch.agent.one import Ring, front_rows, front_windows, res_windows, step_rows, step_windows
    a = argparse.Namespace(**cfg)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(8)
    dev = torch.device(a.learn_device)
    torch.cuda.set_device(dev)
    run = Path(a.run)
    ring = Ring(a.cap, a.envs, arrays)
    res = Ring(a.reserve, 1, rarrays) if rarrays is not None else None
    vault = Ring(a.vault, 1, varrays) if varrays is not None else None
    net, s = load_net(a.ckpt, dev)
    net.train()
    th = TwoHot().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01, eps=1e-6)
    if s.get("opt") and s.get("kind") == "one" and s.get("live") and len(s["opt"]["param_groups"][0]["params"]) == len(list(net.parameters())):
        opt.load_state_dict(s["opt"])
        for g in opt.param_groups:
            g["lr"] = a.lr
    updates = int(s.get("updates", 0))
    u0, rows0 = updates, ring.t
    rng = np.random.default_rng([a.seed, 13])
    w = weights_for(a)
    save = lambda path, full=False: publish({"kind": "one", "live": True, "cfg": net.cfg, "net": net.state_dict(), "updates": updates} | ({"opt": opt.state_dict()} if full else {}), path)
    save(run / "pub.pt")
    save(run / f"ckpt_u{updates}.pt")
    t0 = t_pub = t_log = t_keep = time.time()
    acc, cnt, skips = {}, 0, 0
    parent = torch.multiprocessing.parent_process()
    T = a.P + a.T
    n_res = int(a.bs * a.reserve_share) if res is not None else 0
    n_vlt = max(1, int(round(a.bs * a.vault_share))) if vault is not None and a.vault_share > 0 else 0
    n_fr, frows, vrows = int(round(a.bs * a.front_share)), None, None
    while not (run / "STOP_LEARN").exists() and (parent is None or parent.is_alive()):
        if a.ratio > 0 and (updates - u0) * a.bs * a.T > max(0, ring.t - rows0) * ring.n * a.ratio:
            time.sleep(0.05)
            continue
        if frows is None or updates % 500 == 0:
            frows = front_rows(ring, a.front_q) if n_fr else None
            vrows = step_rows(vault) if n_vlt else None
        rb = res_windows(res, rng, n_res, T) if n_res and res.meta[2] >= 4 else None
        vb = (step_windows(vault, rng, n_vlt, T, a.P, vrows) or res_windows(vault, rng, n_vlt, T)) if n_vlt and vault.meta[2] >= 1 else None
        fb = front_windows(ring, rng, n_fr, T, a.P, frows, tau=a.front_tau) if n_fr else None
        sb = windows(ring, rng, a.bs - sum(len(x[0]) for x in (rb, vb, fb) if x), T)
        if sb is None:
            time.sleep(1.0)
            continue
        bt = fetch(ring, *sb, T, dev, rng=rng)
        for src, wb in ((ring, fb), (res, rb), (vault, vb)):
            if wb is not None:
                b2 = fetch(src, *wb, T, dev, vm=1.0, rng=rng)
                bt = {k: torch.cat([bt[k], b2[k]]) for k in bt}
        with torch.autocast("cuda", torch.bfloat16):
            loss, st = train_loss(net, th, bt, a.P, w, S=a.S, KD=a.KD, pi_on=updates - u0 >= a.pi_warm)
            if dbuf is not None and int(dbuf[2][0]) >= 256:
                nd = int(min(int(dbuf[2][0]), dbuf[0].shape[0]))
                j = torch.as_tensor(rng.integers(0, nd, a.dream_bs))
                zb, tb = dbuf[0][j].to(dev).float(), dbuf[1][j].to(dev).float()
                l_dream = kl_probs(tb, net.pi(zb).float()).mean()
                loss = loss + a.dream_w * l_dream
                st["dream"] = float(l_dream)
        gn = finite_step(net, opt, loss)
        if gn is None:
            skips += 1
            jsonl(run / "learn.jsonl", {"skipped": skips, "updates": updates, "loss": float(loss.detach()) if torch.is_tensor(loss) else None})
            if skips > 50:
                raise SystemExit("50 updates in a row with a non-finite loss or gradient")
            continue
        skips = 0
        updates += 1
        cnt += 1
        for k, v in (st | {"g": gn, "loss": float(loss.detach()), "res_rows": float(len(bt["x"]) - len(sb[0]))}).items():
            acc[k] = acc.get(k, 0.0) + v
        now = time.time()
        if now - t_pub >= a.pub_every:
            save(run / "pub.pt")
            t_pub = now
        if now - t_log >= a.log_every:
            jsonl(run / "learn.jsonl", {"minutes": round((now - t0) / 60, 2), "updates": updates, "updates_per_s": round(cnt / (now - t_log), 2), "judged_rows": int(ring.meta[1]),
                                        "reserve_lives": int(res.meta[2]) if res is not None else 0, "vault_lives": int(vault.meta[2]) if vault is not None else 0,
                                        "dreams": int(dbuf[2][0]) if dbuf is not None else 0} | {k: round(v / cnt, 5) for k, v in acc.items()})
            acc, cnt, t_log = {}, 0, now
        if a.keep_min and now - t_keep >= a.keep_min * 60:
            save(run / f"ckpt_u{updates}.pt", full=True)
            t_keep = now
    save(run / "net.pt", full=True)
    save(run / f"ckpt_u{updates}.pt")


def dreamer(cfg, arrays, varrays=None, dbuf=None):
    from couch.agent.one import Ring, dream, res_windows
    a = argparse.Namespace(**cfg)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(4)
    dev = torch.device(a.dream_device)
    torch.cuda.set_device(dev)
    run = Path(a.run)
    ring = Ring(a.cap, a.envs, arrays)
    vault = Ring(a.vault, 1, varrays) if varrays is not None else None
    dz, dtg, dmeta = dbuf
    th = TwoHot().to(dev)
    rng = np.random.default_rng([a.seed, 29])
    gen = torch.Generator(device=dev).manual_seed(a.seed + 29)
    parent = torch.multiprocessing.parent_process()
    net, mt, m, T = None, 0, None, a.P + a.T
    acc, t_log, t0 = {"batches": 0, "rows": 0, "dreams": 0, "from_vault": 0, "unc": 0.0, "still": 0.0}, time.time(), time.time()
    while not (run / "STOP_LEARN").exists() and (parent is None or parent.is_alive()):
        pub = run / "pub.pt"
        if pub.exists() and pub.stat().st_mtime_ns != mt:
            try:
                s = torch.load(pub, map_location=dev, weights_only=False)
                mt = pub.stat().st_mtime_ns
                if net is None:
                    net = Net(s["cfg"]["size"], ctx=s["cfg"]["ctx"]).to(dev).eval()
                net.load_state_dict(s["net"])
            except Exception:
                time.sleep(1.0)
                continue
        if net is None:
            time.sleep(2.0)
            continue
        use_v = vault is not None and vault.meta[2] >= 1 and rng.random() < a.dream_vault
        src = vault if use_v else ring
        sb = res_windows(vault, rng, a.dream_windows, T) if use_v else windows(ring, rng, a.dream_windows, T)
        if sb is None:
            time.sleep(1.0)
            continue
        bt = fetch(src, *sb, T, dev, rng=rng)
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            out = dream(net, th, bt, a.P, picks=a.dream_picks, n=a.cands, k=a.horizon, kappa=a.kappa, m=m, pw=a.pw, depth=a.dream_depth, gen=gen, rng=rng, death=a.plan_death_cost)
        if out is None:
            continue
        bs, ts, tgt, z, zt, st = out
        m = st["m"] if m is None else 0.99 * m + 0.01 * st["m"]
        rows = (sb[0][bs] + ts) % src.c
        src.pr[rows, sb[1][bs]] = tgt.float().cpu().numpy().astype(np.float16)
        k, i0 = len(z), int(dmeta[0])
        slots = (i0 + torch.arange(k)) % dz.shape[0]
        dz[slots] = z.to(torch.float16).cpu()
        dtg[slots] = zt.to(torch.float16).cpu()
        dmeta[0] = i0 + k
        acc["batches"] += 1
        acc["rows"] += len(rows)
        acc["dreams"] += k
        acc["from_vault"] += int(use_v)
        acc["unc"] += st["unc"]
        acc["still"] += st["still"]
        if time.time() - t_log >= a.log_every:
            nb = max(acc["batches"], 1)
            jsonl(run / "dream.jsonl", {"minutes": round((time.time() - t0) / 60, 2), "reanalysed_rows": acc["rows"], "imagined": acc["dreams"], "batches": acc["batches"],
                                        "from_vault": acc["from_vault"], "unc": round(acc["unc"] / nb, 5), "still_pick": round(acc["still"] / nb, 4), "m": None if m is None else round(m, 5)})
            acc = {k: 0 if isinstance(v, int) else 0.0 for k, v in acc.items()}
            t_log = time.time()


@torch.no_grad()
def rebuild(net, cache, ring, dev, group=4):
    from couch.agent.one import Cache
    L = min(len(net.blocks) * net.ctx, ring.t - ring.lo())
    fresh = Cache(net, ring.n, dev, cache.k.dtype)
    fresh.t = cache.t
    if L <= 0:
        return fresh
    rows = np.arange(ring.t - L, ring.t) % ring.c
    m = min(L, net.ctx)
    slots = torch.arange(cache.t - m, cache.t, device=fresh.tick.device) % net.ctx
    for b0 in range(0, ring.n, group):
        bs = slice(b0, min(ring.n, b0 + group))
        g = lambda k: torch.as_tensor(np.ascontiguousarray(np.swapaxes(getattr(ring, k)[rows, bs], 0, 1))).to(dev)
        keep = []
        with torch.autocast("cuda", torch.bfloat16):
            net(g("x"), g("a"), g("sc"), g("f"), keep=keep)
        for l, (k, v) in enumerate(keep):
            fresh.k[l][bs][:, :, slots] = k[:, :, -m:].to(fresh.k.dtype)
            fresh.v[l][bs][:, :, slots] = v[:, :, -m:].to(fresh.v.dtype)
    fresh.tick[slots] = torch.arange(cache.t - m, cache.t, device=fresh.tick.device)
    return fresh


def atomic(save, path):
    path = Path(path)
    tmp = path.with_name(path.stem + ".tmp.npz")
    save(tmp)
    os.replace(tmp, path)


def frontier_deaths(ring, bar, full, front, back=100):
    rows = np.arange(ring.lo(), ring.t)
    k, n = rows % ring.c, 0
    for b in range(ring.n):
        for q in rows[ring.dead[k, b] & ~ring.hot[k, b] & (ring.r[k, b] <= -0.5 * full)]:
            w = np.arange(max(ring.lo(), q - back), q + 1)
            w = w[(ring.lid[w % ring.c, b] == ring.lid[q % ring.c, b]) & np.isfinite(ring.rt[w % ring.c, b].astype(np.float32))]
            if len(w) and float(ring.rt[w[-1] % ring.c, b]) >= bar and ring.reward(int(q), b, float(full - front)):
                ring.hot[q % ring.c, b] = True
                n += 1
    return n


def relabel_steps(ring, check_pay, near=5):
    n = 0
    for b in range(ring.n):
        r = ring.r[:, b].astype(np.float32)
        big = np.flatnonzero(r >= check_pay - 1.05)
        for k in big:
            w = np.arange(k - near, k + near + 1) % ring.c
            hit = w[ring.ev[w, b] == 1]
            ring.ev[hit, b] = 2
            n += len(hit)
    return n


def reprice(ring, cost, floor=None):
    rows = np.arange(ring.lo(), ring.t)
    k, n = rows % ring.c, 0
    lim = -0.5 * float(cost if floor is None else min(cost, floor))
    for b in range(ring.n):
        for q in rows[ring.dead[k, b] & ~ring.hot[k, b] & (ring.r[k, b] > lim)]:
            n += int(ring.reward(int(q), b, -float(cost)))
    return n


def seed_pay(fpay, path):
    if path and Path(path).exists():
        fpay.hist = [float(r["peak"]) for r in (json.loads(x) for x in open(path) if x.strip()) if float(r.get("peak", -1.0)) > -1.0][-fpay.keep:]
        if len(fpay.hist) >= fpay.need:
            fpay.ref = np.asarray(fpay.hist, np.float64)


def play(a):
    from couch.agent.one import EDGE, MOVE, NA as NA_, OWN, STILLBIT, TEMPO, WANDER, Cache, Frontier, Health, Pain, Ring, move_name, move_prior, move_quick, move_still, plan, probs, reach, sample, schedules, step
    norm = torch.nn.functional.normalize
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    for name in ("STOP", "STOP_LEARN"):
        (run / name).unlink(missing_ok=True)
    n, dev = a.envs, torch.device(a.device)
    learn = not a.frozen
    rng = np.random.default_rng(a.seed)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    net, s0 = load_net(a.ckpt, dev)
    th = TwoHot().to(dev)
    ring = Ring(a.cap if learn else n * 512, n)
    reserve = Ring(a.reserve, 1) if learn and a.reserve else None
    vault = Ring(a.vault, 1) if learn and a.vault else None
    src = Path(a.resume_from) if a.resume_from else None
    if reserve is not None and a.reserve_from:
        reserve.load(a.reserve_from)
        reserve.meta[2] = int(reserve.seg.max()) + 1
    if src is not None and learn:
        for r_, name in ((ring, "learner_replay.npz"), (reserve, "reserve.npz"), (vault, "vault.npz")):
            if r_ is not None and (src / name).exists():
                r_.load(src / name)
                if r_ is not ring:
                    r_.meta[2] = int(r_.seg.max()) + 1
    if learn and a.densify:
        filled = {name: densify(r_, by_seg=r_ is not ring) for r_, name in ((ring, "replay"), (reserve, "reserve"), (vault, "vault")) if r_ is not None}
        print(json.dumps({"densified": filled}), flush=True)
    if learn and src is not None:
        print(json.dumps({"star_steps_relabelled": {name: relabel_steps(r_, a.check_pay) for r_, name in ((ring, "replay"), (reserve, "reserve"), (vault, "vault")) if r_ is not None}}), flush=True)
    if learn and a.death_cost > 0:
        print(json.dumps({"repriced_deaths": {name: reprice(r_, a.death_cost, a.front_death_cost) for r_, name in ((ring, "replay"), (reserve, "reserve"), (vault, "vault")) if r_ is not None}}),
              flush=True)
        bars = [float(smooth3(r["progress"]).max()) for r in (json.loads(x) for x in open(a.bar_from) if x.strip()) if r.get("kind") == "review" and len(r.get("progress") or []) >= 3][-64:] \
            if a.bar_from and Path(a.bar_from).exists() else []
        if len(bars) >= 8 and a.front_death_cost < a.death_cost:
            fb = float(np.percentile(bars, 50)) - 5.0
            print(json.dumps({"frontier_deaths": {name: frontier_deaths(r_, fb, a.death_cost, a.front_death_cost) for r_, name in ((ring, "replay"), (reserve, "reserve"), (vault, "vault"))
                                                  if r_ is not None}, "bar": round(fb, 1)}), flush=True)
    procs, dbuf = [], None
    if learn:
        arrays = ring.share()
        rarrays = reserve.share() if reserve is not None else None
        varrays = vault.share() if vault is not None else None
        if a.dream_device:
            dbuf = (torch.zeros(a.dream_cap, net.d, dtype=torch.float16).share_memory_(), torch.zeros(a.dream_cap, NA_, dtype=torch.float16).share_memory_(),
                    torch.zeros(2, dtype=torch.int64).share_memory_())
        ctx = torch.multiprocessing.get_context("spawn")
        p = ctx.Process(target=learner, args=(vars(a), arrays, rarrays, varrays, dbuf), daemon=True)
        p.start()
        procs.append(p)
        if dbuf is not None:
            q = ctx.Process(target=dreamer, args=(vars(a), arrays, varrays, dbuf), daemon=True)
            q.start()
            procs.append(q)
    json.dump(vars(a) | {"init_updates": s0.get("updates")}, open(run / "config.json", "w"), indent=1)
    if a.rt:
        from couch.adapter.sm64_rt import RtFleet
        env = RtFleet(n, Path(a.saves) if a.saves else run / "sims", a.seed, gpus=tuple(int(g) for g in a.gpus.split(",")), buttons=BUTTONS)
    else:
        from couch.adapter.fleet import make
        env = make(n, Path(a.saves) if a.saves else run / "sims", a.seed, shards=min(8, n), buttons=BUTTONS, gpus=tuple(int(g) for g in a.gpus.split(",")),
                   restart_every=round(a.restart_every * 600))
    senses = Senses(n, dev, a.reader)
    health = Health().to(dev).eval()
    hs = torch.load(CORE / "senses" / "health.pt", map_location=dev, weights_only=False)
    health.load_state_dict({"gate": torch.zeros(())} | dict(hs["health"]))
    pain = Pain(n)
    from couch.agent.hud import Ledger
    counters = Ledger(n) if a.reader else None
    telem, archive = Telem(run), Archive(run) if a.archive else None
    lid0 = int(ring.lid[: min(ring.t, ring.c)].max()) + 1 if ring.t else 0
    lives, scal = Lives(run, n, lid0), Scalars(n)
    s2 = thinker = places = None
    if learn and a.judge_every > 0:
        from couch.agent.s2 import S2
        from couch.agent.judge import BASE, DEV
        from couch.configs import load as game_config
        s2 = S2(model=a.judge_model, effort=a.judge_effort, log=run / "s2.jsonl", max_weekly=a.judge_cap, base=BASE, instructions=DEV, timeout=900.0, workers=a.judge_workers)
        (run / "rubrics").mkdir(parents=True, exist_ok=True)
        rub_dir = src / "rubrics" if src is not None and (src / "rubrics").exists() else Path(a.judge_rubric_dir) if a.judge_rubric_dir else None
        for q in sorted(rub_dir.glob("stars*.json")) if rub_dir else []:
            if not (run / "rubrics" / q.name).exists():
                (run / "rubrics" / q.name).write_text(q.read_text())
        for name in ("milestones.json", "mile_hist.json", "mile_places.json", "task_ids.json"):
            if src is not None and (src / name).exists() and not (run / name).exists():
                (run / name).write_text((src / name).read_text())
        places = Places(run, str(src / "places.json") if src is not None and (src / "places.json").exists() else a.places_from)
        thinker = Thinker(a, run, ring, lives, s2, game_config("sm64")["brief"], counters.held if counters is not None else (lambda i: 0), places)
        thinker.res, thinker.vault = reserve, vault
    cache = Cache(net, n, dev)
    mem_on = a.mem > 0 or live(net.mem_out)
    mem_now = torch.zeros(n, NMEM, device=dev)
    teach_task = learn and thinker is not None and a.task > 0
    front = Frontier(a.front_cap)
    if src is not None and (src / "frontier.npz").exists():
        front.load(src / "frontier.npz")
    elif a.frontier_from:
        front.load(a.frontier_from)
    front.refresh(net, dev)
    goal, t_goal, prac, t_anc, t_near = np.full(n, -1), np.zeros(n, int), np.zeros(n, int), np.zeros(n, int), np.zeros(n, int)
    anchor, phis, p_anc, own_hit = np.zeros(n, bool), np.zeros(n), np.zeros(n), np.zeros(n, int)
    a_code, a_j, a_len, a_row, a_spot, a_born = np.full(n, -1), np.zeros(n, int), np.zeros(n, int), np.zeros(n, int), np.full(n, -1), np.zeros(n, int)
    a_s = np.zeros((n, a.horizon, MOVE + 2), np.uint8)
    prac_life, kinds_seen = {}, {}
    fpay = FrontierPay(n, need=a.pay_need)
    seed_pay(fpay, a.pay_from or (str(src / "lives.jsonl") if src is not None else ""))
    last_fire, t_hot, n_still, last_att = np.full(n, -10 ** 9), np.full(n, -10 ** 9), np.zeros(n, int), {}
    repick, a_ev, win, streak = np.zeros(n, bool), np.zeros(n), [None] * n, np.zeros(n, int)
    ev_hi, ev_rise = np.zeros(n, bool), [[] for _ in range(n)]
    best_phi, t_best = np.full(n, -np.inf), np.zeros(n, int)
    e_old = None
    if thinker is not None:
        thinker.note = lambda i, life: front.note(prac_life.get((i, life)), ring)
    gx = np.zeros((n, *ring.x.shape[2:]), np.int8)
    gvec = torch.zeros(n, net.d, device=dev)
    mgoal = mrun = None
    mode = plan_mask(a.plan, n)
    since = np.full(n, CHUNK)
    blind = np.zeros(n, int)
    t, off = 0, ring.t
    stop_t = (lambda tt, wall: (a.hours and tt * n / 36000 >= a.hours) or (a.minutes and wall >= a.minutes * 60))
    prev_pad, prev_h, prev_kind = np.tile(NOPAD, (n, 1)), np.zeros(n, bool), np.zeros(n, np.uint8)
    frames = env.step(pads(prev_pad, n))
    t_wall = t_log = t_load = t_front = t_save = t_ring = time.time()
    m_pub = llm0 = 0
    saver, t_star = None, None
    zero_acc = lambda: {"death": 0, "coin": 0, "star": 0, "pain": 0, "late": 0, "ticks": 0, "press": np.zeros(NB), "stick": np.zeros(STICK), "held": 0, "plans": 0, "spread": 0.0,
                        "best_gap": 0.0, "w_max": 0.0, "gain": 0.0, "unc": 0.0, "v": 0.0, "stuck": 0, "ignored": 0, "goals": 0, "mile_goals": 0, "reached": 0, "ret_timeout": 0,
                        "anchor_lost": 0, "ret_plans": 0, "far_plans": 0, "rated_in": 0, "att": 0, "att_end": 0, "att_hit": 0, "att_terra": 0, "att_good": 0, "att_still": 0,
                        "att_gain": 0.0, "advised": 0, "own_up": 0.0, "ev_fires": 0, "adv_head": 0, "adv_rows": 0, "still_pick": 0.0, "tg_goals": 0, "pinned": 0, "moved": 0, "arrive_ahead": 0,
                        "hot": 0, "check_pins": 0, "att_quick": 0, "waypoints": 0, "front_deaths": 0, "jammed": 0, "att_front": 0, "lost": 0, "bm_goals": 0, "live_pins": 0, "moved_on": 0, "att_own": 0, "att_wins": 0, "att_stay": 0, "att_wander": 0,
                        "pad_ms": [], "late_pads": 0, "down": 0, "task_n": 0, "task_agree": 0, "own_goals": 0, "own_mile_goals": 0}
    acc = zero_acc()
    secs = collections.Counter()

    def layer(i):
        return int(counters.held(i)) if counters is not None else 0

    def finish(i, r1, why):
        r0, j = int(a_row[i]), int(a_spot[i])
        lo_ = max(r0, ring.lo())
        o = own_pay(ring, lo_, r1, i) if r1 >= lo_ else 0.0
        base = front.baseline(ring, j) if 0 <= j < front.n else 0.0
        front.record(j, int(a_code[i]), int(i), r0, int(r1), o, int(a_born[i]))
        good = o > base + 1e-3
        if learn and not good and r1 >= lo_:
            ring.kw[np.arange(lo_, r1 + 1) % ring.c, i] = 0.0
        acc["att_end"] += 1
        acc["att_hit"] += int(why == "hit")
        acc["att_gain"] += o
        acc["att_good"] += int(good)
        last_att[int(i)] = (r0, int(r1), int(a_code[i]))
        win[i] = (int(a_code[i]), a_s[i].copy(), j, int(lives.lid[i])) if a_ev[i] >= a.win_ev and why != "hit" else None
        acc["att_wins"] += int(win[i] is not None)
        a_code[i], a_ev[i] = -1, 0.0

    def end(i, why):
        if learn:
            ring.judge(lives.start[i] + off, t + off - 1, int(i))
        lives.claim[i] = fpay.claim[i] + lives.fires[i]
        lives.peak[i] = fpay.peak[i] if np.isfinite(fpay.peak[i]) else -1.0
        lives.end(int(i), t, why)
        fpay.reset(int(i))

    def save_state(final=False):
        nonlocal saver
        try:
            atomic(lambda p: front.save(p, ring), run / "frontier.npz")
        except Exception as e:
            print(json.dumps({"save_failed": "frontier", "error": repr(e)}), flush=True)
        if not learn:
            return
        jobs = [(reserve, "reserve.npz"), (vault, "vault.npz")] + ([(ring, "learner_replay.npz")] if final or time.time() - t_ring >= a.ring_every * 60 else [])

        def work():
            for r_, name in jobs:
                if r_ is not None:
                    try:
                        atomic(r_.save, run / name)
                    except Exception as e:
                        print(json.dumps({"save_failed": name, "error": repr(e)}), flush=True)
        if final:
            work()
        elif saver is None or not saver.is_alive():
            saver = threading.Thread(target=work, daemon=True)
            saver.start()
            return any(name == "learner_replay.npz" for _, name in jobs)
        return False

    try:
        while not stop_t(t, time.time() - t_wall):
            c0 = time.perf_counter()
            first = env.dones()
            tok, lives_seen, dark, events = senses(t, frames, first)
            tok_np = tok.cpu().numpy()
            c1 = time.perf_counter()
            secs["sense"] += c1 - c0
            for i in np.flatnonzero(first if t > 0 else np.zeros(n, bool)):
                end(i, "restart")
            sensed = health.read(tok).cpu().numpy()
            sc = scal.step(t, first, dark, sensed, lives_seen, counters, lives.start).astype(np.float16)
            row = ring.add(tok_np, prev_pad, first, ~np.asarray(dark, bool), prev_h, prev_kind, lives.lid.astype(np.int32), sc)
            blind, stuck = unstick(blind, lives_seen, first, a.stuck)
            acc["stuck"] += int(stuck.sum())
            for e in events:
                if ignored(e, lives.start, t):
                    acc["ignored"] += 1
                    continue
                if e["kind"] == "death":
                    acc["death"] += 1
                    fd = bool(t_hot[e["body"]] >= e["a"] - 100)
                    acc["front_deaths"] += int(fd)
                    ok = ring.reward(e["a"] + off, e["body"], -(a.front_death_cost if fd else a.death_cost), death=True)
                    acc["late"] += int(not ok)
                    end(e["body"], "death")
                jsonl(run / "events.jsonl", {"kind": e["kind"], "tick": int(t)} | {k: (v.item() if isinstance(v, np.generic) else v) for k, v in e.items()})
            if counters is not None and senses.read is not None:
                rd = senses.read
                for i, tick, kind, c_ in counters.step(t, rd["coins"], rd["stars"], rd["shown"][:, 1] & ~np.asarray(dark, bool), dark):
                    v = a.coin_pay * c_ if kind == "coin" else a.star_pay
                    ring.reward(tick + off, int(i), float(v), counter=True)
                    acc[kind] += c_
                    lives.paid[i] += v
                    if kind == "star":
                        if learn:
                            hit = np.arange(tick + off - 2, tick + off + 4)
                            ring.ev[hit[(hit >= ring.lo()) & (hit < ring.t)] % ring.c, int(i)] = 2
                        if thinker is not None:
                            thinker.took(int(i))
                            m0 = int(thinker.body_miles()[i])
                            chain = [m0] + thinker.after(m0, int(counters.star_ref[i]) - 1, 99) if m0 >= 0 else []
                            if chain:
                                po = thinker.place_order(chain[-1])[:1]
                                thinker.pins_out.append((int(i), int(tick + off - 10), int(chain[-1]), int(po[0]) if po else -1))
                        t_star = t_star or time.time()
                        jsonl(run / "events.jsonl", {"kind": "star", "tick": int(t), "body": int(i), "at": int(tick), "held": int(counters.star_ref[i])})
                        if lives.start[i] <= tick:
                            end(int(i), "star")
                        else:
                            lives.mark_star(int(i), int(tick))
                        if thinker is not None:
                            thinker.book(int(counters.star_ref[i]))
            lost, back = pain.step(sensed, first, dark)
            for i in np.flatnonzero(lost):
                acc["pain"] += int(lost[i])
                if learn:
                    ring.hurt(row - int(back[i]), int(i), int(lost[i]))
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                h = step(net, cache, tok.to(torch.int8), torch.as_tensor(prev_pad, device=dev), torch.as_tensor(sc, device=dev), torch.as_tensor(first, device=dev))
                if mem_on:
                    ring.mem[row % ring.c] = mem_now.cpu().numpy()
                    h, mem_now = mem_tick(net, h, mem_now)
                if teach_task:
                    tk_now = thinker.tasks()
                    ring.tk[row % ring.c] = tk_now
                    own = net.task(h).float().argmax(-1).cpu().numpy()
                    acc["task_n"] += int((tk_now >= 0).sum())
                    acc["task_agree"] += int(((own == tk_now) & (tk_now >= 0)).sum())
                lg = net.pi(h).float()
                vt = net.values(h, th).min(-1).values.float()
                e_now = norm(net.gemb(tok.to(torch.int8)).float(), dim=-1)
                phi = net.prog(h).float()[:, 0]
                evp = torch.sigmoid(net.ev(h).float()[:, 0])
                plq, pli = net.place(h).float().softmax(-1).max(-1)
                gp = net.gout(h, gvec)[..., NA_:].float().softmax(-1)
            vt_np, phi_np, ev_np = vt.cpu().numpy(), phi.cpu().numpy(), evp.cpu().numpy()
            a_ev[:] = np.where(a_code >= 0, np.maximum(a_ev, ev_np), 0.0)
            hi = ev_np >= a.win_ev
            for i in np.flatnonzero(hi & ~ev_hi):
                ev_rise[i] = [t] + [x for x in ev_rise[i] if t - x <= 100]
            ev_hi = hi
            if thinker is not None:
                for i in np.flatnonzero(hi):
                    thinker.lift(i, ev_np[i], 2 if len(ev_rise[i]) >= 2 else 1)
            c2 = time.perf_counter()
            secs["net"] += c2 - c1
            pconf = plq.cpu().numpy()
            place_now = np.where(pconf >= 0.5, pli.cpu().numpy(), -1)
            lit_now = ~np.asarray(dark, bool)
            lay_now = np.array([layer(i) for i in range(n)])
            stars_now = np.asarray(counters.star_ref) if counters is not None else np.zeros(n)
            if t % 10 == 0 and lit_now.any() and front.ready:
                li = np.flatnonzero(lit_now)
                got = front.see(e_now[li], tok_np[li], phi_np[li], stars_now[li], t, layer=lay_now[li], place=place_now[li])
                np.add.at(lives.new, li[front.born[got] == t], 1)
            phis = np.where(np.asarray(first, bool), phi_np, 0.9 * phis + 0.1 * phi_np)
            for i, v in fpay(phis, lit_now):
                lives.paid[i] += v
                acc["own_up"] += v
                ring.reward(row, i, v)
            aheads = thinker.aheads() if thinker is not None else np.zeros(n, bool)
            astray, best_phi, t_best = lost_bodies(phis, best_phi, t_best, t, fpay.ref, lit_now, np.asarray(first, bool), a.lost_q, 10 * a.lost_s)
            astray &= ~aheads
            if hasattr(env, "hold"):
                env.hold(aheads)
            for i in np.flatnonzero(astray):
                acc["lost"] += 1
                ring.reward(row, int(i), -a.death_cost)
                lives.paid[i] -= a.death_cost
                jsonl(run / "events.jsonl", {"kind": "reset", "env": int(i), "tick": int(t), "why": "lost", "phi": round(float(phis[i]), 3)})
            if a.ev_pay > 0:
                fire = lit_now & (ev_np >= a.ev_fire) & (t - last_fire >= a.ev_gap) & (lives.fires < a.ev_cap)
                for i in np.flatnonzero(fire):
                    last_fire[i] = t
                    lives.fires[i] += 1
                    acc["ev_fires"] += 1
                    ring.reward(row, int(i), a.ev_pay)
                    lives.paid[i] += a.ev_pay
                    if thinker is not None:
                        thinker.ev_rows.setdefault((int(i), int(lives.lid[i])), set()).add(int(row))
                        thinker.anchor(int(i), t, 1, 1.0)
            lives.claim[:] = fpay.claim + lives.fires
            trying = a_code >= 0
            close3, close1 = gp[:, :7].sum(-1).cpu().numpy(), gp[:, :2].sum(-1).cpu().numpy()
            cos = (e_now * gvec).sum(-1).cpu().numpy()
            gi = np.clip(goal, 0, None)
            gpl = np.where(goal >= 0, front.pl[gi], -1)
            pmatch = (gpl >= 0) & (place_now == gpl)
            cmv = thinker.body_miles() if thinker is not None else np.full(n, -1)
            cdv = np.where(aheads, thinker.bm_done, -1) if thinker is not None else np.full(n, -1)
            fm = front.mile[gi]
            mine_spot = (fm == cmv) | ((cdv >= 0) & (fm == cdv))
            ftg = (goal >= 0) & (front.tgw[gi] > 0) & np.where(cmv >= 0, mine_spot, True)
            lvl = fpay.level()
            ahead = ftg & (phis >= lvl) if lvl is not None else np.zeros(n, bool)
            hold = (~ftg | (phis >= lvl - a.tg_margin) | aheads) if lvl is not None else np.ones(n, bool)
            arrive, near = arrived(goal, anchor, cos, close1, close3, pmatch, front.fine, front.wide, ahead, hold, ftg & (cmv >= 0))
            acc["arrive_ahead"] += int((arrive & ahead & ~((cos >= front.fine) | (close1 >= 0.5))).sum())
            np.add.at(front.hits, goal[arrive], 1)
            acc["reached"] += int(arrive.sum())
            anchor[arrive], t_anc[arrive], t_near[arrive], p_anc[arrive] = True, t, t, phis[arrive]
            t_near[near] = t
            if t % 100 == 0:
                if e_old is not None:
                    sim = (e_now * e_old).sum(-1).cpu().numpy()
                    n_still = np.where((sim >= front.fine) & (goal >= 0) & ~anchor, n_still + 1, 0)
                e_old = e_now.clone()
            jam = (n_still >= 2) & (goal >= 0) & ~anchor
            acc["jammed"] += int(jam.sum())
            late = ((goal >= 0) & ~anchor & (t - t_goal >= 10 * a.return_max)) | jam
            gone = anchor & ~near & (t - t_near >= 10 * a.away_max)
            acc["ret_timeout"] += int(late.sum())
            acc["anchor_lost"] += int(gone.sum())
            prac[anchor & near] += 1
            mile_places = thinker.mile_places() if thinker is not None else set(front.mplaces)
            if thinker is not None and mile_places:
                front.mplaces = sorted(mile_places)
            cur_mile = thinker.cur_mile if thinker is not None else "any"
            named = (goal >= 0) & ((front.tgw[gi] > 0) | np.isin(front.pl[gi], list(mile_places)))
            mult = np.where(named, a.mile_practise, 1.0)
            moved = anchor & (goal >= 0) & (phis > p_anc + a.moved)
            acc["moved"] += int(moved.sum())
            wayp = anchor & (goal >= 0) & (front.tgw[gi] > 0) & ~mine_spot & (cmv >= 0)
            acc["waypoints"] += int(wayp.sum())
            done = np.asarray(first, bool) | late | gone | moved | wayp | repick | (anchor & ((prac >= 10 * a.practise * mult) | (t - t_anc >= 20 * a.practise * mult))) | ((goal < 0) & (t - t_goal >= 10 * a.practise))
            for i in np.flatnonzero((done | (lost > 0)) & trying):
                finish(i, row, "hit" if lost[i] > 0 and not done[i] else "cut")
            repick[:] = False
            star_now = thinker.star_miles() if thinker is not None else set()
            allow_now = star_now
            if thinker is not None and done.any() and front.n:
                tgm, mm, pg = front.tgw[:front.n] > 0, front.mile[:front.n], front.prog[:front.n]
                cur_p = pg[tgm & (mm == thinker.cur_mile)]
                lim = 0.5 * float(cur_p.max()) if len(cur_p) else -np.inf
                way = {int(q) for q in np.unique(mm[tgm]) if q >= 0 and int(q) not in star_now and float(pg[tgm & (mm == q)].max()) < lim}
                allow_now = (star_now - set(thinker.upcoming(99))) | way
            for i in np.flatnonzero(done):
                w_ = None
                if mode[i] and front.n:
                    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                        r_ = reach(net.gout(h[i:i + 1].expand(front.n, -1), front.e[:front.n])[..., NA_:]).float().cpu().numpy()
                    w_ = front.gains(phis[i], r_ / max(float(r_.max()), 1e-9) + 1e-3)
                    if wayp[i] or jam[i]:
                        w_[goal[i]] = 0.0
                n_still[i] = 0
                g = -1
                if mode[i] and aheads[i] and front.n:
                    on_, tg_, mm_, pl_, won_ = front.lay[:front.n] == lay_now[i], front.tgw[:front.n] > 0, front.mile[:front.n], front.pl[:front.n], front.won[:front.n]
                    for m_ in dict.fromkeys((int(cmv[i]), int(cdv[i]))):
                        p1 = thinker.place_order(m_)[:1] if m_ >= 0 else []
                        at_ = np.isin(pl_, p1) if p1 else np.zeros(front.n, bool)
                        for mask in (on_ & won_ & (mm_ == m_), on_ & tg_ & (mm_ == m_) & at_, on_ & at_, on_ & tg_ & (mm_ == m_)):
                            if m_ >= 0 and g < 0:
                                g = front.choose_in(rng, w_, mask)
                    acc["bm_goals"] += int(g >= 0)
                m_i = int(thinker.own_miles.get(int(i), thinker.cur_mile)) if thinker is not None else -1
                if mode[i] and g < 0 and thinker is not None and m_i != thinker.cur_mile and front.n:
                    allow_i = thinker.star_miles(m_i) - set(thinker.after(m_i, layer(i), 99))
                    g = front.pick(rng, own_weights(front, w_, allow_i), mile=m_i, share=a.mile_share, layer=lay_now[i], places=thinker.places_of(m_i), rank=False,
                                   allow=allow_i, reach_frac=a.reach_frac)
                    acc["own_goals"] += 1
                    acc["own_mile_goals"] += int(g >= 0 and int(front.mile[g]) == m_i)
                    own_hit[i] += int(g >= 0 and int(front.mile[g]) == m_i)
                if mode[i] and g < 0:
                    g = front.pick(rng, w_, mile=cur_mile, share=a.mile_share, layer=lay_now[i], places=mile_places, rank=False, allow=allow_now, reach_frac=a.reach_frac)
                goal[i], t_goal[i], prac[i], anchor[i] = g, t, 0, False
                if g >= 0:
                    front.tried(g)
                    gx[i], gvec[i] = front.x[g], front.e[g]
                    acc["goals"] += 1
                    acc["mile_goals"] += int(front.tgw[g] > 0 or int(front.pl[g]) in mile_places)
                    acc["tg_goals"] += int(front.tgw[g] > 0)
            at0 = anchor & near
            tries = frontier_tries(phis, fpay.ref, lit_now, at0 | ((a_code >= 0) & (a_j < a_len)), a.try_q, a.try_p, rng)
            at = at0 | tries
            toward = (goal >= 0) & ~at
            hp, held, kind = prev_pad.copy(), np.ones(n, bool), np.zeros(n, np.uint8)
            pp = np.zeros((n, NA_), np.float16)
            fresh = ~mode & (rng.random(n) >= a.stick)
            if fresh.any():
                pa = sample(lg, gen).cpu().numpy()
                hp[fresh], held[fresh], kind[fresh] = pa[fresh], False, 5
                pp[fresh] = probs(lg).cpu().numpy()[fresh].astype(np.float16)
            due = mode & (since >= CHUNK)
            c3 = time.perf_counter()
            secs["decide"] += c3 - c2
            if due.any():
                for i in np.flatnonzero(due & (a_code >= 0) & (a_j >= a_len)):
                    finish(i, row, "end")
                trying = a_code >= 0
                start, cont = due & at & ~trying, due & trying
                terra = sorted({move_code(q) for qs in thinker.combos[-8:] for q in qs} - {0}) if thinker is not None else []
                far = close3 < a.far_close
                groups = ((start, "start"), (cont, "cont"), (due & toward & ~trying & ~far, "back"), (due & toward & ~trying & far, "far"), (due & (goal < 0) & ~trying & ~at, "free"))
                for grp, how in groups:
                    if not grp.any():
                        continue
                    ids = np.flatnonzero(grp)
                    idx = torch.as_tensor(ids, device=dev)
                    F, codes, spots, own = None, [], None, np.zeros(len(ids), bool)
                    if how == "start":
                        F = np.zeros((len(ids) * a.cands, a.horizon, MOVE + 2), np.uint8)
                        spots = np.where((goal[ids] >= 0) & ~tries[ids], goal[ids], front.nearest(e_now[idx], layer=lay_now[ids]))
                        acc["att_front"] += int(tries[ids].sum())
                        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                            ap = net.adv(h[idx]).float().softmax(-1).cpu().numpy()
                        for r_, i in enumerate(ids):
                            sp = int(spots[r_])
                            tm = front.advice(sp, e_now[i], place_now[i])
                            if not tm:
                                tm = [int(c) for c in np.argsort(-ap[r_])[:4] if c and ap[r_, c] >= a.adv_min]
                                acc["adv_head"] += int(bool(tm))
                            tm = tm or terra
                            w, win[i] = win[i], None
                            if w is not None and w[3] == int(lives.lid[i]) and w[2] == sp and streak[i] < 4:
                                c = w[0]
                                F[r_ * a.cands:(r_ + 1) * a.cands] = w[1]
                                streak[i] += 1
                                acc["att_stay"] += 1
                            elif aheads[i] and rng.random() < a.wander:
                                streak[i] = 0
                                c = WANDER
                                F[r_ * a.cands:(r_ + 1) * a.cands, :, MOVE + 1] = int(rng.choice(EDGE)) + 1
                                acc["att_wander"] += 1
                            else:
                                streak[i] = 0
                                c = front.choose(sp, move_prior(tm), ring, rng, a.puct)
                                F[r_ * a.cands:(r_ + 1) * a.cands, :, :MOVE + 1] = schedules(c, a.cands, a.horizon, rng, a.tail)
                            codes.append(c)
                            own[r_] = c in (OWN, WANDER)
                            acc["att"] += 1
                            acc["att_own"] += int(own[r_])
                            acc["att_terra"] += int((c & ~TEMPO) in tm or (c & ~(TEMPO | STILLBIT)) in tm)
                            acc["att_still"] += int(move_still(c))
                            acc["att_quick"] += int(move_quick(c))
                            kinds_seen[c] = kinds_seen.get(c, 0) + 1
                            if thinker is not None and 0 <= sp < front.n and (front.tgw[sp] > 0 or int(front.pl[sp]) in mile_places):
                                thinker.mtry[(int(i), int(lives.lid[i]))] = t
                                if front.tgw[sp] > 0:
                                    thinker.ptry.setdefault((int(i), int(lives.lid[i])), []).append(int(t))
                    elif how == "cont":
                        F = np.zeros((len(ids) * a.cands, a.horizon, MOVE + 2), np.uint8)
                        own = np.isin(a_code[ids], (OWN, WANDER))
                        for r_, i in enumerate(ids):
                            seg = a_s[i, a_j[i]:]
                            F[r_ * a.cands:(r_ + 1) * a.cands, :len(seg)] = seg
                    by_goal = how == "back"
                    dvec = torch.full((len(ids),), float(a.plan_death_cost), device=dev)
                    with torch.autocast("cuda", torch.bfloat16):
                        pad_p, tgt, pst = plan(net, th, h[idx], n=a.cands, k=a.horizon, kappa=a.kappa, m=mgoal if by_goal else mrun,
                                               goal=gvec[idx] if how != "free" else None, score_goal=by_goal, gen=gen,
                                               force=None if F is None else torch.as_tensor(F, device=dev), pw=0.0 if by_goal else a.pw,
                                               still=a.still if how in ("start", "cont") else a.still_travel, cdmg=a.cdmg, death=dvec,
                                               free=torch.as_tensor(np.repeat(own, a.cands), device=dev) if own.any() else None)
                    hp[grp], held[grp], kind[grp] = pad_p.cpu().numpy(), False, {"start": 3, "cont": 3, "back": 2, "far": 2, "free": 1}[how]
                    acc["still_pick"] += pst["still"] * len(ids)
                    if by_goal:
                        mgoal = pst["m"] if mgoal is None else 0.99 * mgoal + 0.01 * pst["m"]
                        acc["ret_plans"] += len(ids)
                        continue
                    acc["far_plans"] += len(ids) if how == "far" else 0
                    mrun = pst["m"] if mrun is None else 0.99 * mrun + 0.01 * pst["m"]
                    tg = tgt.float().cpu().numpy()
                    if F is not None:
                        tg[~own, STICK:STICK + MOVE] = 0.05 + 0.9 * hp[grp][~own, 1:1 + MOVE]
                    pp[grp] = tg.astype(np.float16)
                    acc["plans"] += len(ids)
                    for key in ("spread", "best_gap", "w_max", "gain", "unc"):
                        acc[key] += pst[key] * len(ids)
                    if how == "start":
                        pick = pst["pick"].cpu().numpy()
                        for r_, i in enumerate(ids):
                            a_s[i] = F[r_ * a.cands + pick[r_]]
                            pressed = np.flatnonzero(a_s[i][:, :MOVE].any(-1))
                            a_len[i] = a.horizon if own[r_] else min(a.horizon, (int(pressed[-1]) + 1 if len(pressed) else 0) + a.tail)
                            a_code[i], a_j[i], a_row[i], a_spot[i], a_born[i] = codes[r_], 0, row, spots[r_], front.born[spots[r_]] if spots[r_] >= 0 else -1
                            prac_life[(int(i), int(lives.lid[i]))] = int(spots[r_])
                a_j[start | cont] += 1
                since[due] = 0
            since += 1
            c4 = time.perf_counter()
            secs["plan"] += c4 - c3
            if learn:
                ring.pp[row % ring.c] = pp
            lives.vpeak = np.maximum(lives.vpeak, vt_np)
            acc["v"] += float(vt_np.mean())
            if thinker is not None and thinker.cur_mile >= 0 and front.n:
                g2 = np.clip(goal, 0, None)
                hot = (goal >= 0) & (front.tgw[g2] > 0) & ((front.mile[g2] == cmv) | ((cdv >= 0) & (front.mile[g2] == cdv))) & (at0 | (close3 >= 0.5) | (cos >= front.wide)) & lit_now
                press = ((hp[:, 1:1 + MOVE] > 0) & (prev_pad[:, 1:1 + MOVE] == 0)).any(-1)
                acc["hot"] += int(hot.sum())
                t_hot[hot] = t
                if learn:
                    ring.hot[row % ring.c] = (t - t_hot) <= 100
                aim = ((np.maximum(phi_np, phis) >= np.quantile(fpay.ref, a.check_q)) & lit_now if fpay.ref is not None else hot) | (aheads & hot)
                for i in np.flatnonzero(aim & press):
                    thinker.anchor(int(i), t, 2 if aheads[i] else 0, float(phis[i]))
            if thinker is not None:
                thinker.tick(t, frames, place_now, phi_np, pconf)
                thinker.step(t, off)
                while thinker.moved_on:
                    i = thinker.moved_on.pop(0)
                    repick[i] = goal[i] < 0 or int(front.mile[goal[i]]) not in (int(thinker.bm[i]), int(thinker.bm_done[i]))
                    acc["moved_on"] += 1
                while thinker.rated:
                    i, rws, vls = thinker.rated.pop()
                    ok = [k for k, r_ in enumerate(rws) if ring.lo() <= r_ < ring.t and ring.lit[r_ % ring.c, i]]
                    if ok and front.ready:
                        rr = np.array([rws[k] for k in ok]) % ring.c
                        xs = np.ascontiguousarray(ring.x[rr, i])
                        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                            ee = norm(net.gemb(torch.as_tensor(xs, device=dev)).float(), dim=-1)
                        front.see(ee, xs, np.array([vls[k] for k in ok]) / 5.0, np.round(ring.sc[rr, i, 5].astype(np.float32) * 120), t, count=False, layer=layer(i), place=ring.pl[rr, i])
                        acc["rated_in"] += len(ok)
                while thinker.advice:
                    i, life, rows_at, codes, mile = thinker.advice.pop()
                    for r_ in rows_at:
                        if not (front.ready and ring.lo() <= r_ < ring.t):
                            continue
                        rs = r_ % ring.c
                        xs = np.ascontiguousarray(ring.x[rs, i][None])
                        rt_ = float(ring.rt[rs, i])
                        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                            ee = norm(net.gemb(torch.as_tensor(xs, device=dev)).float(), dim=-1)
                        j = int(front.see(ee, xs, np.array([rt_ / 5.0 if np.isfinite(rt_) else phis[i]]), np.round(ring.sc[rs:rs + 1, i, 5].astype(np.float32) * 120), t, count=False,
                                          layer=layer(i), place=ring.pl[rs:rs + 1, i])[0])
                        front.advise(j, codes, place=int(ring.pl[rs, i]))
                        acc["advised"] += 1
                        rows_ = np.arange(max(ring.lo(), r_ - 30), min(ring.t, r_ + 31))
                        rows_ = rows_[ring.lid[rows_ % ring.c, i] == ring.lid[rs, i]]
                        ring.adv[rows_ % ring.c, i] = (list(codes) + [-1] * 4)[:4]
                        acc["adv_rows"] += len(rows_)
                while thinker.goals_out and front.ready:
                    m_, won = thinker.goals_out.pop(0)
                    same = front.mile[:front.n] == m_
                    front.tgw[:front.n][same] *= 0.5
                    front.tgw[:front.n][same & (front.tgw[:front.n] < 0.06)] = 0.0
                    codes = thinker.codes(m_)
                    for rank, (i, r_, v, plc_) in enumerate(won):
                        if not ring.lo() <= r_ < ring.t:
                            continue
                        rs = r_ % ring.c
                        xs = np.ascontiguousarray(ring.x[rs, i])
                        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                            ee = norm(net.gemb(torch.as_tensor(xs[None], device=dev)).float(), dim=-1)
                        j = front.pin(ee[0], xs, v / 5.0, int(round(float(ring.sc[rs, i, 5]) * 120)), t, layer=layer(i), place=plc_ if plc_ >= 0 else int(ring.pl[rs, i]),
                                      w=1.0 / (1 + rank), mile=m_)
                        if codes:
                            front.advise(j, codes, mile=m_)
                        acc["pinned"] += 1
                while thinker.goals_now and front.ready:
                    i, life_, rv, m_, codes = thinker.goals_now.pop(0)
                    js = []
                    for rank, (r_, v) in enumerate(rv[:4]):
                        if not ring.lo() <= r_ < ring.t or int(ring.lid[r_ % ring.c, i]) != life_:
                            continue
                        rs = r_ % ring.c
                        xs = np.ascontiguousarray(ring.x[rs, i])
                        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                            ee = norm(net.gemb(torch.as_tensor(xs[None], device=dev)).float(), dim=-1)
                        j = front.pin(ee[0], xs, v / 5.0, int(round(float(ring.sc[rs, i, 5]) * 120)), t, layer=layer(i), place=int(ring.pl[rs, i]), w=1.0 / (1 + rank), mile=m_)
                        if codes:
                            front.advise(j, codes, mile=m_)
                        js.append(j)
                    acc["live_pins"] += len(js)
                    if js and int(lives.lid[i]) == life_ and (goal[i] < 0 or int(front.mile[goal[i]]) != m_):
                        repick[i] = True
                while thinker.pins_out and front.ready:
                    i, r_, m_, plc_ = thinker.pins_out.pop(0)
                    if not ring.lo() <= r_ < ring.t:
                        continue
                    rs = r_ % ring.c
                    xs = np.ascontiguousarray(ring.x[rs, i])
                    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                        ee = norm(net.gemb(torch.as_tensor(xs[None], device=dev)).float(), dim=-1)
                    rt_ = float(ring.rt[rs, i])
                    j = front.pin(ee[0], xs, max(rt_ / 5.0 if np.isfinite(rt_) else 0.0, (fpay.level() or 0.0) + 0.5), int(round(float(ring.sc[rs, i, 5]) * 120)), t, layer=layer(i),
                                  place=plc_ if plc_ >= 0 else int(ring.pl[rs, i]), w=1.0, mile=m_, won=True)
                    codes = thinker.codes(m_)
                    if codes:
                        front.advise(j, codes, mile=m_)
                    acc["check_pins"] += 1
            if archive is not None:
                archive.add(t + off, frames, hp, lives_seen, first)
            if (stuck | astray).any():
                env.restart(stuck | astray)
                for i in np.flatnonzero(stuck):
                    jsonl(run / "events.jsonl", {"kind": "reset", "env": int(i), "tick": int(t), "why": "lives unreadable"})
            c5 = time.perf_counter()
            secs["think"] += c5 - c4
            frames = env.step(pads(hp, n))
            secs["env"] += time.perf_counter() - c5
            if a.rt:
                lat = env.latency_ms()
                acc["pad_ms"].append(lat[np.isfinite(lat)])
                acc["late_pads"] += int(env.late_actions().sum())
                acc["down"] += int((~env.live()).sum())
            telem.add(t + off, env.telem())
            prev_pad, prev_h, prev_kind = hp, held, kind
            acc["press"] += hp[:, 1:].sum(0)
            acc["held"] += int(held.sum())
            acc["stick"] += np.bincount(hp[:, 0], minlength=STICK)
            acc["ticks"] += n
            t += 1
            for p in procs:
                if not p.is_alive():
                    raise RuntimeError(f"a learning process exited with code {p.exitcode}")
            if time.time() - t_load >= a.pub_every:
                if learn and (run / "pub.pt").exists():
                    mt = (run / "pub.pt").stat().st_mtime_ns
                    if mt != m_pub:
                        net.load_state_dict(torch.load(run / "pub.pt", map_location=dev, weights_only=False)["net"])
                        cache = rebuild(net, cache, ring, dev)
                        m_pub = mt
                with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                    front.refresh(net, dev, ring, rng)
                    gvec = norm(net.gemb(torch.as_tensor(gx, device=dev)).float(), dim=-1)
                t_load = time.time()
            if time.time() - t_save >= a.save_every * 60:
                if save_state():
                    t_ring = time.time()
                t_save = time.time()
            if time.time() - t_log >= a.log_every:
                now = time.time()
                if thinker is not None and counters is not None:
                    for i in np.flatnonzero(counters.steady()):
                        k = thinker.unheld(int(i), int(counters.star_ref[i]))
                        if k:
                            jsonl(run / "events.jsonl", {"kind": "unheld", "tick": int(t), "body": int(i), "held": int(counters.star_ref[i]), "dropped": k})
                steps = max(acc["ticks"] // n, 1)
                pr = acc["stick"] / max(acc["stick"].sum(), 1)
                rowl = {"tick": t, "row": t + off, "minutes": round((now - t_wall) / 60, 3), "body_hours": round(t * n / 36000, 4), "env_steps_per_s": round(acc["ticks"] / (now - t_log), 1),
                        "death": acc["death"], "front_deaths": acc["front_deaths"], "coin": acc["coin"], "star": acc["star"], "pain_units": acc["pain"], "late": acc["late"], "stuck": acc["stuck"], "ignored": acc["ignored"],
                        "held": round(acc["held"] / max(acc["ticks"], 1), 4), "press": dict(zip(BUTTONS[:NB], (acc["press"] / max(acc["ticks"], 1)).round(4).tolist())),
                        "stick_entropy": round(float(-(pr[pr > 0] * np.log(pr[pr > 0])).sum()), 3), "still_share": round(float(pr[12]), 4), "v": round(acc["v"] / steps, 4),
                        "plans": acc["plans"], "plan_spread": round(acc["spread"] / max(acc["plans"], 1), 4), "plan_best_gap": round(acc["best_gap"] / max(acc["plans"], 1), 4),
                        "plan_w_max": round(acc["w_max"] / max(acc["plans"], 1), 4), "plan_gain": round(acc["gain"] / max(acc["plans"], 1), 4), "plan_unc": round(acc["unc"] / max(acc["plans"], 1), 5),
                        "pay": {"level": fpay.level(), "up": round(acc["own_up"], 3), "ev_fires": acc["ev_fires"]}, "plan_m": None if mrun is None else round(mrun, 5),
                        "lives": np.asarray(lives_seen).tolist(), "ms_per_tick": {k: round(1000 * v / steps, 2) for k, v in secs.items()}}
                rowl["front"] = {"n": front.n, "delta": round(front.delta, 4), "fine": round(front.fine, 4), "goals": acc["goals"], "mile_goals": acc["mile_goals"], "reached": acc["reached"],
                                 "ret_timeout": acc["ret_timeout"], "anchor_lost": acc["anchor_lost"], "returning": int(toward.sum()), "at_goal": int(at.sum()), "anchored": int(anchor.sum()),
                                 "ret_plans": acc["ret_plans"], "far_plans": acc["far_plans"], "rated_in": acc["rated_in"], "advised": acc["advised"], "attempts": acc["att"], "att_ended": acc["att_end"],
                                 "att_hit": acc["att_hit"], "att_good": acc["att_good"], "att_still": acc["att_still"], "att_quick": acc["att_quick"], "att_terra": acc["att_terra"], "att_pay": round(acc["att_gain"] / max(acc["att_end"], 1), 4),
                                 "moves": {move_name(c): k for c, k in sorted(kinds_seen.items(), key=lambda kv: -kv[1])[:6]}, "spots_tried": len(front.kinds), "spots_advised": len(front.moves),
                                 "mile_spots": int((front.mile[:front.n] >= 0).sum()), "adv_head": acc["adv_head"], "adv_rows": acc["adv_rows"], "tg_spots": int((front.tgw[:front.n] > 0).sum()),
                                 "tg_goals": acc["tg_goals"], "pinned": acc["pinned"], "moved": acc["moved"], "arrive_ahead": acc["arrive_ahead"], "hot": acc["hot"], "check_pins": acc["check_pins"], "waypoints": acc["waypoints"], "jammed": acc["jammed"], "att_front": acc["att_front"], "lost": acc["lost"], "bm_goals": acc["bm_goals"], "live_pins": acc["live_pins"], "moved_on": acc["moved_on"], "ahead": int(aheads.sum()), "att_own": acc["att_own"], "att_wins": acc["att_wins"], "att_stay": acc["att_stay"], "att_wander": acc["att_wander"], "own_goals": acc["own_goals"], "own_mile_goals": acc["own_mile_goals"],
                                 "tg_by_mile": {int(q): int(((front.tgw[:front.n] > 0) & (front.mile[:front.n] == q)).sum()) for q in set(front.mile[:front.n][front.tgw[:front.n] > 0].tolist())},
                                 "top_prog": round(float(front.prog[:front.n].max()), 3) if front.n else None}
                if a.rt:
                    ms = np.concatenate([np.zeros(0)] + acc["pad_ms"])
                    rowl["rt"] = {"frame_to_pad_ms": {q: round(float(np.percentile(ms, p)), 1) for q, p in (("p50", 50), ("p95", 95), ("max", 100))} if ms.size else None,
                                  "late_pads": round(acc["late_pads"] / max(acc["ticks"], 1), 4), "booting": round(acc["down"] / max(acc["ticks"], 1), 4),
                                  "dropped_frames": int(env.stats()["dropped_frames"].sum()), "deadlines": env.deadline_stats()}
                if teach_task:
                    rowl["task_agree_with_teacher"] = round(acc["task_agree"] / acc["task_n"], 3) if acc["task_n"] else None
                if s2 is not None:
                    rowl["llm_calls_per_body_hour"] = round((s2.count - llm0) / max(acc["ticks"] / 36000, 1e-9), 1)
                    llm0 = s2.count
                if thinker is not None:
                    rowl["thinker"] = dict(thinker.stats) | {"s2": s2.stats(), "bar": thinker.tbar.value(), "queue": len(thinker.queue), "cur_mile": thinker.cur_mile, "mile_places": sorted(mile_places),
                                                             "check_queue": len(thinker.cq), "checking": len(thinker.checking),
                                                             "miles": len(thinker.miles), "buttons": [BUTTONS[j] for j in np.flatnonzero(thinker.bias())], "own_miles": {str(i): int(m) for i, m in thinker.own_miles.items()},
                                                             "own_mile_goals_by_body": {str(i): int(own_hit[i]) for i in thinker.own_miles}}
                    if places is not None:
                        rowl["places"] = dict(places.stats) | {"canon": len(places.canon), "pending": len(places.pending)}
                jsonl(run / "log.jsonl", rowl)
                print(json.dumps(rowl), flush=True)
                t_log = now
                acc = zero_acc()
                secs = collections.Counter()
                kinds_seen = {}
            if (run / "STOP").exists() or (a.after_star and t_star is not None and time.time() - t_star >= a.after_star * 60):
                break
    finally:
        if procs:
            (run / "STOP_LEARN").touch()
        for fn in (telem.flush, (archive.close if archive is not None else None), (thinker.close if thinker is not None else None)):
            if fn is not None:
                try:
                    fn()
                except Exception as e:
                    print(json.dumps({"close_failed": repr(e)}), flush=True)
        if saver is not None:
            saver.join(1800)
        save_state(final=True)
        try:
            json.dump({"ticks": t, "body_hours": round(t * n / 36000, 4), "ring_t": ring.t, "off": off}, open(run / "meta.json", "w"), indent=1)
        except Exception:
            pass
        for p in procs:
            p.join(900)
        for fn in ((s2.close if s2 is not None else None), env.close):
            if fn is not None:
                try:
                    fn()
                except Exception as e:
                    print(json.dumps({"close_failed": repr(e)}), flush=True)


def play_args(argv):
    ap = argparse.ArgumentParser(description="one plays: every part of the network learns together from its own lives, Terra reviews them, and the agent plans with its own world model")
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", required=True, help="a one network: net.pt of an offline fit, or pub.pt / ckpt_u<k>.pt / net.pt of a live run")
    ap.add_argument("--envs", type=int, default=32)
    ap.add_argument("--minutes", type=float, default=0.0)
    ap.add_argument("--hours", type=float, default=0.0, help="game body-hours (frozen reads)")
    ap.add_argument("--frozen", type=int, default=0)
    ap.add_argument("--rt", type=int, default=0)
    ap.add_argument("--size", default="")
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--gpus", default="2")
    ap.add_argument("--learn-device", default="cuda:1")
    ap.add_argument("--dream-device", default="cuda:0", help="the process that re-analyses stored decisions and rehearses attempts in imagination; empty for none")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stick", type=float, default=0.75, help="policy bodies repeat their previous pad with this probability")
    ap.add_argument("--plan", default="all", choices=("all", "off"), help="every body plans, or none (the policy alone, for frozen reads)")
    ap.add_argument("--cands", type=int, default=64)
    ap.add_argument("--horizon", type=int, default=10, help="imagined chunks of 0.3 s per plan")
    ap.add_argument("--kappa", type=float, default=2.0, help="search sharpness: imagined score gaps are read in units of kappa times the agent's own typical spread")
    ap.add_argument("--still", type=float, default=0.25, help="share of the planner's candidates that hold the stick still during practice")
    ap.add_argument("--still-travel", type=float, default=0.1, help="the same while travelling")
    ap.add_argument("--cdmg", type=float, default=0.1, help="the planner's cost per wedge of imagined damage (damage is never paid)")
    ap.add_argument("--restart-every", type=float, default=60.0)
    ap.add_argument("--saves", default="")
    ap.add_argument("--stuck", type=int, default=250, help="ticks with the lives count unreadable (a game over) before the game restarts")
    ap.add_argument("--reader", default=str(CORE / "senses" / "reader.pt"))
    ap.add_argument("--archive", type=int, default=0)
    ap.add_argument("--log-every", type=float, default=60.0)
    ap.add_argument("--pub-every", type=float, default=30.0)
    ap.add_argument("--keep-min", type=float, default=30.0)
    ap.add_argument("--save-every", type=float, default=15.0, help="minutes between saves of the frontier, the reserve and the success store")
    ap.add_argument("--ring-every", type=float, default=60.0, help="minutes between saves of the whole replay")
    ap.add_argument("--resume-from", default="", help="a run directory whose replay, reserve, success store, frontier, places and lives this run continues")
    ap.add_argument("--after-star", type=float, default=0.0, help="live minutes to keep playing after the first star, then stop (0: no stop)")
    ap.add_argument("--cap", type=int, default=1_800_000)
    ap.add_argument("--reserve", type=int, default=200_000)
    ap.add_argument("--reserve-share", type=float, default=0.25)
    ap.add_argument("--reserve-from", default="")
    ap.add_argument("--vault", type=int, default=100_000, help="rows of the success store: lives with events or stars, never overwritten by ordinary kept lives")
    ap.add_argument("--vault-share", type=float, default=0.1)
    ap.add_argument("--front-share", type=float, default=0.25, help="share of each training batch drawn from windows around moments Terra rated in the top of its progress scale")
    ap.add_argument("--front-q", type=float, default=0.9)
    ap.add_argument("--front-tau", type=float, default=5.0, help="those windows favour the highest ratings: a moment rated this many points higher on Terra's 0-100 scale is drawn e times as often, so a new best-rated situation is learned within minutes")
    ap.add_argument("--sil", type=float, default=1.0, help="weight of imitating the pads pressed in the 3 s before each step Terra verified, averaged over those rows alone")
    ap.add_argument("--sil-other", type=float, default=0.1, help="weight of imitating the pads before a verified step toward another star, relative to the current star's steps")
    ap.add_argument("--task", type=float, default=0.0, help="weight of learning, from the agent's own state and memory, which star the body is working toward - a head taught by the star of the thinker's milestone for the body, so the shared state holds the goal and every head can use it (0: off)")
    ap.add_argument("--mem", type=float, default=0.0, help="give each body a recurrent memory the network reads every tick, beyond its 25.6-s attention window: a gated state updated from the network's own state, stored in the replay so the learner unrolls it through each window; its read-out starts at zero (0: off)")
    ap.add_argument("--step-w", type=float, default=1.0, help="weight of ranking the progress sense by verified steps: within a life, moments after a step rank above those before it, and the last seconds before a step rise")
    ap.add_argument("--event-starts", type=int, default=1, help="half of the imagined roll-outs in a window with an event start in the 3 s before it")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--P", type=int, default=128)
    ap.add_argument("--T", type=int, default=256)
    ap.add_argument("--S", type=int, default=16)
    ap.add_argument("--KD", type=int, default=17)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--ratio", type=float, default=32.0, help="rows trained per new row, at most")
    ap.add_argument("--pi-warm", type=int, default=1000, help="updates before the outcome loss moves the policy (the values re-fit to the new pay first)")
    ap.add_argument("--awr", type=float, default=1.0)
    ap.add_argument("--kl", type=float, default=0.5)
    ap.add_argument("--kr", type=float, default=0.5, help="weight of the re-analysed planner targets")
    ap.add_argument("--cons-w", type=float, default=20.0, help="weight of the world model's consistency with the trunk's own next states")
    ap.add_argument("--sig", type=float, default=0.5)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--prog-w", type=float, default=1.0)
    ap.add_argument("--dream-cap", type=int, default=65536)
    ap.add_argument("--dream-bs", type=int, default=256)
    ap.add_argument("--dream-w", type=float, default=0.5)
    ap.add_argument("--dream-windows", type=int, default=8)
    ap.add_argument("--dream-picks", type=int, default=16)
    ap.add_argument("--dream-depth", type=int, default=3)
    ap.add_argument("--dream-vault", type=float, default=0.5, help="share of dream batches drawn from the success store once it holds a life")
    ap.add_argument("--death-cost", type=float, default=1.0, help="a sensed death costs this much (owner D032: a death costs something even before any progress)")
    ap.add_argument("--plan-death-cost", type=float, default=1.0, help="price of an imagined death in search and dreams everywhere: the pay of a real death stays low near the frontier (R385), the actions that lead to one are still avoided")
    ap.add_argument("--front-death-cost", type=float, default=0.2, help="cost of a death within 10 s of being near Terra's spot for the frontier milestone: going for a new star dies more")
    ap.add_argument("--coin-pay", type=float, default=0.1)
    ap.add_argument("--star-pay", type=float, default=50.0)
    ap.add_argument("--min-life", type=float, default=20.0)
    ap.add_argument("--tail", type=int, default=3, help="chunks of 0.3 s a practice move holds the stick still after its last press, to see what it did")
    ap.add_argument("--puct", type=float, default=1.0, help="weight of the prior and count term when practice chooses its next move at a spot")
    ap.add_argument("--pw", type=float, default=1.0, help="weight of the imagined rise of the progress sense in the planner's score")
    ap.add_argument("--own-pay", type=int, default=1, help="Terra rates progress and does not pay it; the agent pays itself")
    ap.add_argument("--pay-need", type=int, default=20, help="lives before own pay starts: each new step of a life's progress pays the share of recent lives that never reached it")
    ap.add_argument("--pay-from", default="", help="a lives.jsonl whose peaks seed the frontier level")
    ap.add_argument("--wander", type=float, default=0.5, help="share of a body-ahead's tries at its spot that hold a random full stick direction for the whole try (buttons from its policy), exploring the changed world near its next step")
    ap.add_argument("--win-ev", type=float, default=0.7, help="a practice try during which the event sense reached this, not ended by a hit, is played again at once at the same spot with the same timing (win-stay); else the next move is chosen as usual")
    ap.add_argument("--ev-fire", type=float, default=0.95, help="the event head pays when its probability crosses this")
    ap.add_argument("--ev-pay", type=float, default=0.3, help="provisional pay of one event-head firing; Terra's close-up check of the try tops it up to --check-pay or takes it back")
    ap.add_argument("--ev-gap", type=int, default=30, help="ticks between two pays of the event head in one body")
    ap.add_argument("--ev-cap", type=int, default=3, help="event-head pays per life at most")
    ap.add_argument("--adv-min", type=float, default=0.15, help="the advice head proposes a move at a spot without Terra's advice when it gives the move at least this probability")
    ap.add_argument("--practise", type=float, default=30.0, help="seconds of practice after reaching a frontier moment, then the next goal; a moment Terra picked for a step on the way is a waypoint, left on arrival")
    ap.add_argument("--mile-practise", type=float, default=3.0, help="practice lasts this many times longer at a spot Terra named for the next milestone")
    ap.add_argument("--mile-share", type=float, default=0.9, help="share of goals drawn from the moments Terra picked for the current milestone (else the spots at its named place), by reach")
    ap.add_argument("--goal-every", type=float, default=120.0, help="seconds between Terra's picks of the remembered moments closest to where the next milestone's move is made")
    ap.add_argument("--live-every", type=float, default=60.0, help="seconds between Terra's looks at a body that completed a step in this life; it rates the frames and picks where the next step is made")
    ap.add_argument("--live-span", type=float, default=90.0, help="seconds of the body's recent play Terra sees in that look")
    ap.add_argument("--live-frames", type=int, default=24)
    ap.add_argument("--goal-k", type=int, default=24, help="moments Terra compares in one pick")
    ap.add_argument("--goal-min", type=int, default=6, help="moments needed before Terra picks")
    ap.add_argument("--goal-pool", type=int, default=96, help="recent candidate moments kept: the peaks and advised frames of reviewed lives")
    ap.add_argument("--tg-margin", type=float, default=0.5, help="practice at Terra's spot for the frontier milestone continues while the body's progress sense stays within this of the level a typical life reaches")
    ap.add_argument("--moved", type=float, default=2.0, help="practice at a spot ends once the body's progress sense has risen this far since it arrived there (the milestone moved on)")
    ap.add_argument("--densify", type=int, default=1, help="spread the resumed replay's Terra ratings over the rows between them, as new reviews do")
    ap.add_argument("--return-max", type=float, default=180.0, help="seconds allowed to reach a goal; then a new goal")
    ap.add_argument("--away-max", type=float, default=20.0, help="seconds a body may stay away from the spot it practises at; then a new goal")
    ap.add_argument("--reach-frac", type=float, default=0.05, help="a body takes a Terra-picked goal only when the best one is at least this fraction as reachable (by the goal head) and promising as the best frontier spot; else the best reachable step")
    ap.add_argument("--try-q", type=float, default=0.9, help="a body whose own progress sense is at least this quantile of recent lives' peaks is at the frontier and tries Terra's moves there, wherever its goal is")
    ap.add_argument("--try-p", type=float, default=0.7, help="chance per decision that a body at the frontier starts a try")
    ap.add_argument("--check-q", type=float, default=0.5, help="Terra checks a body's presses only while its progress sense, raw or smoothed, is at least this quantile of recent lives' peaks")
    ap.add_argument("--lost-q", type=float, default=0.1, help="a body below this quantile of recent lives' peaks that has not passed its own life's best for --lost-s is lost: the game restarts, costing a death")
    ap.add_argument("--lost-s", type=float, default=90.0)
    ap.add_argument("--far-close", type=float, default=0.3, help="returns travel by their own progress and value (which knows the moat) while the goal head gives the goal less than this chance of being within 3.3 s; a body whose view barely changes for 20 s gives up the goal")
    ap.add_argument("--front-cap", type=int, default=4096)
    ap.add_argument("--frontier-from", default="")
    ap.add_argument("--places-from", default="", help="Terra's canonical places (places.json) to start the place book with")
    ap.add_argument("--judge-every", type=float, default=240.0)
    ap.add_argument("--judge-review", type=int, default=16)
    ap.add_argument("--judge-frames", type=int, default=64)
    ap.add_argument("--judge-keep", type=float, default=1500.0)
    ap.add_argument("--judge-zoom", type=int, default=3)
    ap.add_argument("--judge-workers", type=int, default=20)
    ap.add_argument("--check-pay", type=float, default=3.0, help="pay of a try that Terra's close-up check finds completed one of its next milestones toward the star")
    ap.add_argument("--check-rate", type=float, default=30.0, help="close-up checks of tries at Terra's frontier spots per live minute at most")
    ap.add_argument("--screen", type=float, default=0.0, help="a try whose event sense never fired and across which the agent's own progress sense rose less than this is not sent to Terra (0: every try is sent)")
    ap.add_argument("--audit", type=float, default=0.1, help="share of screened tries still sent to Terra, to measure the steps screening misses")
    ap.add_argument("--check-inflight", type=int, default=16)
    ap.add_argument("--check-frames", type=int, default=15, help="frames of a try shown at full resolution, 0.2 s apart, after one frame from before it")
    ap.add_argument("--judge-model", default="gpt-6.1-terra")
    ap.add_argument("--judge-effort", default="high")
    ap.add_argument("--judge-cap", type=float, default=98.0)
    ap.add_argument("--judge-rubric-dir", default=str(CORE / "terra" / "rubrics"))
    ap.add_argument("--bar-from", default=str(CORE / "terra" / "judge.jsonl"))
    ap.add_argument("--bar-need", type=int, default=24)
    ap.add_argument("--zoom-before", type=float, default=15.0)
    ap.add_argument("--zoom-after", type=float, default=5.0)
    ap.add_argument("--event-pay", type=float, default=0.3, help="pay of a step toward another star (Terra's check or review); the current star's steps pay --check-pay")
    ap.add_argument("--events-max", type=int, default=4)
    a = ap.parse_args(argv)
    if a.rt and not a.frozen:
        raise SystemExit("real-time play is for frozen reads (H5); training runs lock-step")
    return a


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("teacher", "fit", "eval"):
        play(play_args(sys.argv[1:]))
        return
    ap = argparse.ArgumentParser(description="one: a single network (eyes, memory, imagination, heads) that plays, plans and learns from its own experience")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("teacher", help="the parent network's choice distribution on every row of one of its replays")
    t.add_argument("--replay", required=True)
    t.add_argument("--ckpt", default=str(CORE / "baselines" / "l9_habit.pt"))
    t.add_argument("--out", required=True)
    t.add_argument("--device", default="cuda:0")
    t.add_argument("--burn", type=int, default=200)
    f = sub.add_parser("fit", help="learn from stored own play (world model, heads, the parent's choices)")
    for p in (f,):
        p.add_argument("--run", required=True)
        p.add_argument("--size", default="M")
        p.add_argument("--ctx", type=int, default=256)
        p.add_argument("--minutes", type=float, default=60.0)
        p.add_argument("--lr", type=float, default=3e-4)
        p.add_argument("--warm", type=int, default=1000)
        p.add_argument("--kl", type=float, default=1.0)
        p.add_argument("--cons-w", type=float, default=20.0)
        p.add_argument("--keep-min", type=float, default=15.0)
        p.add_argument("--init", default="", help="continue a trained one network (its new parts start fresh)")
        p.add_argument("--pl", nargs="*", default=[], help="place labels (one .npy per replay, from scripts/places.py)")
    e = sub.add_parser("eval", help="held-out gates: executed vs shuffled pads by horizon, prediction vs persistence, deaths, value, the parent's choices")
    e.add_argument("--ckpt", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--batches", type=int, default=16)
    e.add_argument("--shuffles", type=int, default=15)
    e.add_argument("--horizons", default="1,3,7,17")
    for p in (f, e):
        p.add_argument("--replays", nargs="+", required=True)
        p.add_argument("--pp", nargs="+", required=True)
        p.add_argument("--device", default="cuda:0")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--bs", type=int, default=16)
        p.add_argument("--P", type=int, default=128)
        p.add_argument("--T", type=int, default=256)
        p.add_argument("--S", type=int, default=16)
        p.add_argument("--KD", type=int, default=17)
        p.add_argument("--held", type=int, default=28, help="bodies at or above this index are held out")
    a = ap.parse_args()
    {"teacher": teacher, "fit": fit, "eval": evaluate}[a.cmd](a)


if __name__ == "__main__":
    if not {"-h", "--help"} & set(sys.argv) and f"/runs/lab/{os.environ.get('LAB_CARD', '-')}/" not in str(Path(__file__).resolve()):
        raise SystemExit("start this with scripts/lab.py launch <card> (AGENTS.md, protocol 2)")
    main()
