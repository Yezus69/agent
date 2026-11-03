import argparse
import collections
import json
import os
import queue
import sys
import threading
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.one import CHUNK, NA, NSC, STICK, Net, TwoHot, fetch, move_code, pad32, policy, publish, train_loss, windows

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


class Frozen:
    def __init__(self, path, pp=None, final=1500):
        z = np.load(path)
        self.x = npz_memmap(path, "x")
        self.c, self.n = self.x.shape[:2]
        self.meta = np.array([int(z["t"]), 0, 0, 0])
        for k in ("a", "r", "G", "f", "dead", "h"):
            setattr(self, k, np.ascontiguousarray(z[k]))
        live = "jd" in z.files
        self.pain = (1.0 if live else -1.0) * np.asarray(z["pain"], np.float32) if "pain" in z.files else np.zeros((self.c, self.n), np.float32)
        sc = np.asarray(z["sc"]) if "sc" in z.files else np.zeros((self.c, self.n, NSC), np.float16)
        self.sc = (sc if live or sc.shape[-1] == NSC else sc[..., SC_KEEP]).astype(np.float16)
        self.lit = np.asarray(z["lit"]) if live else np.ones((self.c, self.n), bool)
        self.lid = np.asarray(z["lid"]) if live else np.zeros((self.c, self.n), np.int32)
        self.rt = np.asarray(z["rt"]) if live else np.full((self.c, self.n), np.nan, np.float16)
        self.pp = np.asarray(z["pp"]) if live else np.load(pp) if pp else np.zeros((self.c, self.n, NA), np.float16)
        self.tg = np.asarray(z["tg"]) if live else np.tile(np.arange(self.n, dtype=np.int16), (self.c, 1))
        self.adv = np.asarray(z["adv"]) if "adv" in z.files else np.full((self.c, self.n, 4), -1, np.int16)
        self.ev = np.asarray(z["ev"]) if "ev" in z.files else np.full((self.c, self.n), -1, np.int8)
        if not live:
            order = (self.t + np.arange(self.c)) % self.c
            self.lid[order] = np.cumsum(self.f[order], 0).astype(np.int32)
        if live:
            self.jd = np.asarray(z["jd"])
        else:
            order = (self.t + np.arange(self.c)) % self.c
            self.jd = np.zeros((self.c, self.n), bool)
            self.jd[order[: self.c - final]] = True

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


def fit(a):
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    dev = torch.device(a.device)
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    rings = [Frozen(p, pp) for p, pp in zip(a.replays, a.pp)]
    weights = np.array([r.c * r.n for r in rings], float)
    weights /= weights.sum()
    train_bodies = np.arange(a.held)
    torch.manual_seed(a.seed)
    net = (load_net(a.init, dev)[0].train() if a.init else Net(a.size, ctx=a.ctx).to(dev)).to(memory_format=torch.channels_last)
    th = TwoHot().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01, eps=1e-6)
    w = {"rec": 1.0, "cons": 1.0, "dec": 1.0, "v": 1.0, "rew": 1.0, "dead": 1.0, "pain": 1.0, "prog": 1.0, "imag": 1.0, "kl": a.kl, "goal": 1.0, "gpi": 1.0}
    nparam = sum(p.numel() for p in net.parameters())
    json.dump(vars(a) | {"params": nparam}, open(run / "config.json", "w"), indent=1)
    batches = prefetcher(rings, weights, a.seed, a.bs, a.P + a.T, train_bodies, dev)
    t0 = t_log = t_keep = time.time()
    u, acc, cnt = 0, {}, 0
    while time.time() - t0 < a.minutes * 60:
        bt = next(batches)
        lr = a.lr * min(1.0, (u + 1) / a.warm)
        for g in opt.param_groups:
            g["lr"] = lr
        with torch.autocast("cuda", torch.bfloat16):
            loss, st = train_loss(net, th, bt, a.P, w, S=a.S, KD=a.KD, pi_on=False)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
        opt.step()
        u += 1
        cnt += 1
        for k, v in (st | {"g": float(gn), "loss": float(loss)}).items():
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
    missing, extra = net.load_state_dict(s["net"], strict=False)
    if extra or any(not k.startswith(("goal.", "gn.", "adv.", "ev.")) for k in missing):
        raise SystemExit(f"{path} does not fit the one network: missing {missing}, unexpected {extra}")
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
            allseq = torch.cat([seqs[:, None], alt], 1).reshape(N * (M + 1), CHUNK * KMAX, -1)
            hh = h[bi, t0].reshape(N, -1).repeat_interleave(M + 1, 0)
            alive = torch.ones(N * (M + 1), device=dev)
            for k in range(1, KMAX + 1):
                ach = pad32(allseq[:, CHUNK * (k - 1):CHUNK * k]).to(dev)
                with torch.autocast("cuda", torch.bfloat16):
                    hh = net.dyn(hh, ach).float()
                alive = alive * (1 - torch.sigmoid(net.dead(hh).float()[:, 0]))
                if k in horizons:
                    tgt = h[bb, (t0 + CHUNK * k).reshape(-1)]
                    d = (hh.view(N, M + 1, -1) - tgt[:, None]).pow(2).mean(-1)
                    auc[k].append(((d[:, 1:] > d[:, :1]).float() + 0.5 * (d[:, 1:] == d[:, :1]).float()).mean(-1).cpu())
                    real = hh.view(N, M + 1, -1)[:, 0]
                    with torch.autocast("cuda", torch.bfloat16):
                        xp = net.dec(real).float()
                    xt = (bt["x"][bb, (t0 + CHUNK * k).reshape(-1)].float() / 32).clamp(-4, 4)
                    x0 = (bt["x"][bb, t0.reshape(-1)].float() / 32).clamp(-4, 4)
                    pred[k].append((xp - xt).pow(2).mean((1, 2, 3)).cpu())
                    pers[k].append((x0 - xt).pow(2).mean((1, 2, 3)).cpu())
                if k == 10:
                    risk = 1 - alive.view(N, M + 1)[:, 0]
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
    import re
    idx = {n.upper().replace("-", "_"): j for j, n in enumerate(names)}
    out = []
    for s in texts or []:
        steps = []
        for step in re.split(r",|\bTHEN\b|;|->", str(s).upper().replace("-", "_")):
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


class OwnPay:
    def __init__(self, n, win, step, warm=20):
        self.q = [collections.deque(maxlen=win) for _ in range(n)]
        self.lev, self.base, self.claim = np.full(n, np.nan), np.full(n, np.nan), np.zeros(n)
        self.step, self.warm = step, warm

    def reset(self, i):
        self.q[i].clear()
        self.lev[i] = self.base[i] = np.nan
        self.claim[i] = 0.0

    def __call__(self, phis, lit):
        out = []
        for i in np.flatnonzero(lit):
            self.q[i].append(float(phis[i]))
            if len(self.q[i]) < self.warm:
                continue
            med = float(np.median(self.q[i]))
            if np.isnan(self.lev[i]):
                self.lev[i] = self.base[i] = med
                continue
            self.claim[i] = max(self.claim[i], med - self.base[i])
            k = int((med - self.lev[i]) / self.step)
            if k:
                self.lev[i] += k * self.step
                out.append((int(i), k * self.step))
        return out


class Lives:
    def __init__(self, run, n):
        self.path, self.n = Path(run) / "lives.jsonl", n
        self.lid, self.start, self.paid, self.vpeak = np.zeros(n, int), np.zeros(n, int), np.zeros(n), np.full(n, -1e9)
        self.claim, self.new = np.zeros(n), np.zeros(n, int)
        self.spans = {}

    def end(self, i, t, why):
        jsonl(self.path, {"body": int(i), "life": int(self.lid[i]), "start": int(self.start[i]), "end": int(t), "why": why, "paid": round(float(self.paid[i]), 4),
                          "vpeak": round(float(self.vpeak[i]), 4), "claim": round(float(self.claim[i]), 4), "new_places": int(self.new[i])})
        star = 1e6 if why == "star" else 0.0
        self.spans[(int(i), int(self.lid[i]))] = (int(self.start[i]), int(t), float(self.vpeak[i]) + star, why, float(self.claim[i]) + star, int(self.new[i]))
        self.lid[i] += 1
        self.start[i], self.paid[i], self.vpeak[i], self.claim[i], self.new[i] = t, 0.0, -1e9, 0.0, 0


class Thinker:
    def __init__(self, a, run, ring, lives, s2, brief, held):
        from concurrent.futures import ThreadPoolExecutor
        from couch.agent.judge import REVIEW, ZOOM_EVENTS
        self.a, self.run, self.ring, self.lives, self.s2, self.brief, self.held = a, Path(run), ring, lives, s2, brief, held
        for d in ("rubrics", "judge_sheets"):
            (self.run / d).mkdir(parents=True, exist_ok=True)
        self.schema = {"type": "object", "properties": {"frames": REVIEW["properties"]["frames"], "buttons": {"type": "array", "items": {"type": "string"}},
                       "events": ZOOM_EVENTS["properties"]["events"]}, "required": ["frames", "buttons", "events"], "additionalProperties": False}
        self.own = bool(getattr(a, "own_pay", 0))
        self.rng = np.random.default_rng([a.seed, 7])
        self.pool = ThreadPoolExecutor(8)
        self.jpg, self.lid = {}, {}
        self.cur, self.born = np.full(lives.n, -1), np.zeros(lives.n, int)
        self.queue, self.pending, self.notes, self.asks = [], [], {}, {}
        self.tbar = TerraBar(50.0, 64, need=a.bar_need)
        if a.bar_from:
            rows = [json.loads(x) for x in open(a.bar_from) if x.strip()]
            self.tbar.hist = [float(smooth3(r["progress"]).max()) for r in rows if r.get("kind") == "review" and len(r.get("progress") or []) >= 3][-64:]
        self.t_next = time.time() + 30.0
        self.stats = {"rounds": 0, "asked": 0, "answered": 0, "relabelled": 0, "relabel_new": 0.0, "zoom_asked": 0, "zoomed": 0, "judged": 0, "rated_rows": 0}
        self.combos, self.pays, self.res, self.rated, self.advice, self.note = [], [], None, [], [], None

    def bias(self):
        named = [m for m in self.combos[-32:] if m]
        if not named:
            return np.zeros(NB, bool)
        share = np.mean([[any(c >> j & 1 for q in m for c in q) for j in range(NB)] for m in named], 0)
        return share >= 0.25

    def book(self, h):
        from couch.agent.judge import GAME_RUBRIC, game_rubric_prompt
        if h in self.notes:
            return self.notes[h]
        p = self.run / "rubrics" / f"stars{h}.json"
        if p.exists():
            self.notes[h] = json.load(open(p))["stars"]
            return self.notes[h]
        f = self.asks.get(h)
        if f is None:
            self.asks[h] = self.s2.ask(game_rubric_prompt(self.brief, h, fine=True), [], schema=GAME_RUBRIC, key=f"rubric{h}")
        elif f.done():
            ans = f.result() or {}
            del self.asks[h]
            if ans.get("stars"):
                json.dump(ans, open(p, "w"), indent=1)
                self.notes[h] = ans["stars"]
                return self.notes[h]
        return None

    @staticmethod
    def enc(f):
        import cv2
        return cv2.imencode(".jpg", np.ascontiguousarray(cv2.resize(f, (256, 192), interpolation=cv2.INTER_AREA)[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 85])[1]

    def frame(self, k, i):
        import cv2
        return cv2.imdecode(self.jpg[k][i].result(), cv2.IMREAD_COLOR)[..., ::-1]

    def tick(self, t, frames):
        if t % ZT == 0:
            self.jpg[t] = [self.pool.submit(self.enc, np.array(f)) for f in frames]
            self.lid[t] = self.lives.lid.copy()
        for i in np.flatnonzero(self.lives.lid != self.cur):
            if self.cur[i] >= 0:
                why = self.lives.spans.get((int(i), int(self.cur[i])), (0, 0, 0, ""))[3]
                self.queue.append((int(i), int(self.cur[i]), int(self.born[i]), int(t - 1), max(0, int(self.held(i)) - (why == "star"))))
            self.cur[i], self.born[i] = self.lives.lid[i], t
        old = t - 10 * self.a.judge_keep
        for k in [k for k in self.jpg if k < old]:
            self.jpg.pop(k)
            self.lid.pop(k, None)

    def ticks(self, i, life, lo, hi):
        return [k for k in range(lo - lo % ZT, hi + 1, ZT) if k >= lo and k in self.lid and self.lid[k][i] == life]

    def step(self, t, off):
        if self.pending and all(p["fut"].done() for p in self.pending):
            self.collect()
        if not self.pending and time.time() >= self.t_next:
            self.reviews(off)
            self.t_next = time.time() + self.a.judge_every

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
            rub = self.book(h)
            if rub is None:
                continue
            self.queue.remove(q)
            ks = self.ticks(i, life, born, end)
            if len(ks) < 8:
                self.unpaid(q, off)
                continue
            sent += 1
            secs = (end - born) // 10
            kk = [ks[s] for s in sorted(set(np.linspace(0, len(ks) - 1, int(min(self.a.judge_frames, max(8, secs)))).round().astype(int).tolist()))]
            imgs = life_sheets([self.frame(k, i) for k in kk], [f"#{n + 1}  t={(k - born) // 10}s" for n, k in enumerate(kk)])
            key = f"v{self.stats['rounds']:03d}_{len(self.pending):02d}_b{i}"
            if self.stats["rounds"] < 2:
                for s_, im in enumerate(imgs):
                    cv2.imwrite(str(self.run / "judge_sheets" / f"{key}_{s_}.jpg"), im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
            note = self.note(i, life) if self.note is not None else ""
            tried = (" In this life the agent also practised at one spot of its frontier, trying a move there again and again. Over all its lives it has tried these "
                     "moves at that spot (tries, and the largest rise of your rating that followed each, in points): " + note + ".") if note else ""
            text = game_review_prompt(self.brief, h, len(kk), secs, rub, True).rsplit(" Answer with JSON:", 1)[0] + tried + EVENTS.replace("in the stretch", "in this life") + (
                " Also give, as \"buttons\", one to four controller button combinations for the next move that would get nearer the star nearest to being won"
                + (" - moves it has not tried enough at that spot, or the ones that raised your rating" if note else "") + ", using only "
                "these button names: " + ", ".join(BUTTONS[:NB]) + "; join buttons pressed together with \"+\" (for example \"A\", \"A+Z\", \"B\") and the steps of a move made of several presses in a row with \" then \" (for example \"A then Z\"). Answer with JSON: "
                "{\"frames\": [{\"n\": <frame number>, \"place\": \"<a few words>\", \"progress\": <0-100>}, ...], \"buttons\": [\"<combination>\", ...], \"events\": [{\"n\": <frame number>, "
                "\"what\": \"<a few words>\"}, ...]}, one frames entry per frame, in order.")
            self.pending.append({"key": key, "kind": "review", "body": i, "life": life, "born": born, "end": end, "ticks": kk, "row_off": off, "held": h,
                                 "fut": self.s2.ask(text, imgs, schema=self.schema, key=key, scale=1)})
        self.stats["rounds"] += 1
        self.stats["asked"] += sent

    def rate(self, i, rows, vals):
        ring = self.ring
        for r_, v in zip(rows, vals):
            if ring.lo() <= r_ < ring.t:
                ring.rt[r_ % ring.c, i] = np.float16(v)
                self.stats["rated_rows"] += 1
        self.rated.append((int(i), [int(r) for r in rows], [float(v) for v in vals]))

    def judged(self, i, lo, hi, total, rows, star=False, events=0):
        from couch.agent.one import keep
        self.ring.judge(lo, hi, i)
        self.stats["judged"] += 1
        self.pays = (self.pays + [float(total)])[-200:]
        if self.res is None:
            return
        cut = np.percentile(self.pays, 80) if len(self.pays) >= 20 else np.inf
        if star or events or (total > 0 and total >= cut):
            rows = sorted(int(r) for r in rows)
            r0, r1 = (rows[0], rows[-1]) if rows else (hi, hi)
            m = keep(self.res, self.ring, max(lo, r0 - 600), min(hi, r1 + 100), i)
            self.stats["kept"] = self.stats.get("kept", 0) + int(m > 0)
            self.stats["kept_rows"] = self.stats.get("kept_rows", 0) + m

    def events(self, i, p, ans, wide):
        ring, off = self.ring, p["row_off"]
        evs = sorted({int(e["n"]) for e in ans.get("events") or [] if isinstance(e, dict) and isinstance(e.get("n"), (int, float)) and 1 <= int(e["n"]) <= len(p["ticks"])})
        for k in p["ticks"]:
            r_ = k + off
            if ring.lo() <= r_ < ring.t and ring.ev[r_ % ring.c, i] < 1:
                ring.ev[r_ % ring.c, i] = 0
        paid = []
        for n_ in evs[:self.a.events_max]:
            r_ = p["ticks"][n_ - 1] + off
            for d in range(-wide, wide + 1):
                if ring.lo() <= r_ + d < ring.t:
                    ring.ev[(r_ + d) % ring.c, i] = 1
            if self.a.event_pay > 0 and ring.lo() <= r_ < ring.t and not ring.dead[r_ % ring.c, i] and ring.reward(r_, i, self.a.event_pay):
                paid.append(int(r_))
        self.stats["ev_labelled"] = self.stats.get("ev_labelled", 0) + len(p["ticks"])
        self.stats["events"] = self.stats.get("events", 0) + len(paid)
        return paid

    def collect(self):
        ring, zooms = self.ring, []
        for p in self.pending:
            ans = p.pop("fut").result() or {}
            got = {int(f["n"]): float(f["progress"]) for f in ans.get("frames", []) if isinstance(f, dict) and "n" in f and "progress" in f}
            ks = [(k, got[n + 1]) for n, k in enumerate(p["ticks"]) if n + 1 in got]
            i = int(p["body"])
            row = {k: v for k, v in p.items() if k not in ("ticks", "coarse")} | {"frames": len(p["ticks"]), "answered": len(got), "progress": [round(v, 1) for _, v in ks],
                                                                                 "tk": [int(k) for k, _ in ks]}
            if p["kind"] == "zoom":
                self.stats["zoomed"] += bool(got)
                self.rate(i, [k + p["row_off"] for k, _ in ks], [v for _, v in ks])
                res = relabel(ring, i, p["lo"], p["hi"], [k + p["row_off"] for k, _ in ks], [v for _, v in ks], p["bar"]) if len(ks) >= 4 and not self.own else None
                row["relabel"] = res
                paid = self.events(i, p, ans, 2) if got else []
                row["events_paid"] = paid
                cnew, crows = p["coarse"]
                if res:
                    cnew, crows = cnew - res["old"] + res["new"], [r_ for r_ in crows if not p["lo"] <= r_ <= p["hi"]] + res["rows"]
                self.judged(i, p["jlo"], p["jhi"], cnew + self.a.event_pay * len(paid), crows + paid, star=p.get("star", False), events=len(paid))
                jsonl(self.run / "judge.jsonl", row)
                continue
            self.stats["answered"] += bool(got)
            if got:
                self.combos.append(combo_masks(ans.get("buttons", []), BUTTONS[:NB]))
                row["buttons"] = list(ans.get("buttons", []))[:4]
                codes = sorted({move_code(m) for m in self.combos[-1]} - {0})
                if codes and ks:
                    sm = smooth3([v for _, v in ks])
                    self.advice.append((i, int(p["life"]), int(ks[int(np.argmax(sm))][0] + p["row_off"]), codes))
            span = self.lives.spans.get((i, int(p["life"])))
            if len(ks) >= 3 and span is not None:
                vals = np.array([v for _, v in ks], float)
                self.rate(i, [k + p["row_off"] for k, _ in ks], vals)
                ev_paid = self.events(i, p, ans, 3)
                row["events_paid"] = ev_paid
                bar = self.tbar.value()
                self.tbar.add(vals)
                lo, hi = span[0] + p["row_off"], span[1] + p["row_off"] - 1
                if self.own and bar is not None:
                    sm = smooth3(vals)
                    res = {"old": 0.0, "new": round(max(0.0, float(sm.max()) - bar) / 5.0, 4), "writes": 0, "peak": round(float(sm.max()), 2), "bar": round(float(bar), 2),
                           "rows": [int(ks[int(np.argmax(sm))][0] + p["row_off"])] + ev_paid}
                else:
                    res = relabel(ring, i, lo, hi, [k + p["row_off"] for k, _ in ks], vals, bar) if bar is not None else None
                row["relabel"] = res if bar is not None else {"skipped": "warm"}
                star = span[3] == "star"
                if res is not None:
                    self.stats["relabelled"] += 1
                    self.stats["relabel_new"] += res["new"]
                    if (res["peak"] >= bar or star) and self.a.judge_zoom > 0:
                        zooms.append((res["peak"] + (1e6 if star else 0.0), p | {"star": star, "coarse": (res["new"], list(res["rows"]))}, ks, bar, lo, hi))
                    else:
                        self.judged(i, lo, hi, res["new"], res["rows"], star=star, events=len(ev_paid))
                else:
                    self.judged(i, lo, hi, 0.0, ev_paid, star=star, events=len(ev_paid))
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
        kpk = end if p.get("star") else ks[int(np.argmax(sm))][0]
        zk = self.ticks(i, life, max(born, kpk - int(10 * self.a.zoom_before)), min(end, kpk + int(10 * self.a.zoom_after)))[-96:]
        if len(zk) < 8:
            self.judged(i, lo, hi, p["coarse"][0], p["coarse"][1], star=p["star"])
            return
        zbar = max([bar] + [float(v) for (k, _), v in zip(ks, sm) if k < zk[0]])
        near = lambda k0: min(ks, key=lambda kv: abs(kv[0] - k0))[1]
        imgs = life_sheets([self.frame(k, i) for k in zk], [f"#{n + 1}  t={(k - born) / 10:.1f}s" for n, k in enumerate(zk)])
        key = f"z{self.stats['rounds']:03d}_b{i}"
        text = game_zoom_events_prompt(self.brief, p["held"], len(zk), (zk[-1] - zk[0]) / 10, self.book(p["held"]), near(zk[0]), near(zk[-1]))
        self.pending.append({"key": key, "kind": "zoom", "body": i, "life": life, "born": born, "end": end, "ticks": zk, "row_off": p["row_off"], "bar": zbar,
                             "lo": zk[0] + p["row_off"], "hi": zk[-1] + p["row_off"], "jlo": lo, "jhi": hi, "star": p["star"], "coarse": p["coarse"],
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


def learner(cfg, arrays, rarrays=None):
    from couch.agent.one import Ring, res_windows
    a = argparse.Namespace(**cfg)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(8)
    dev = torch.device(a.learn_device)
    torch.cuda.set_device(dev)
    run = Path(a.run)
    ring = Ring(a.cap, a.envs, arrays)
    res = Ring(a.reserve, 1, rarrays) if rarrays is not None else None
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
    w = {"rec": 1.0, "cons": 1.0, "dec": 1.0, "v": 1.0, "rew": 1.0, "dead": 1.0, "pain": 1.0, "prog": a.prog_w, "imag": 1.0, "awr": a.awr, "kl": a.kl, "sig": a.sig, "beta": a.beta,
         "goal": 1.0, "gpi": 1.0}
    save = lambda path, full=False: publish({"kind": "one", "live": True, "cfg": net.cfg, "net": net.state_dict(), "updates": updates} | ({"opt": opt.state_dict()} if full else {}), path)
    save(run / "pub.pt")
    save(run / f"ckpt_u{updates}.pt")
    t0 = t_pub = t_log = t_keep = time.time()
    acc, cnt = {}, 0
    parent = torch.multiprocessing.parent_process()
    T = a.P + a.T
    n_res = int(a.bs * a.reserve_share) if res is not None else 0
    while not (run / "STOP_LEARN").exists() and (parent is None or parent.is_alive()):
        if (updates - u0) * a.bs * a.T > max(0, ring.t - rows0) * ring.n * a.ratio:
            time.sleep(0.05)
            continue
        sb = windows(ring, rng, a.bs - n_res, T)
        if sb is None:
            time.sleep(1.0)
            continue
        bt = fetch(ring, *sb, T, dev, rng=rng)
        rb = res_windows(res, rng, n_res, T) if n_res and res.meta[2] >= 4 else None
        if rb is not None:
            bt2 = fetch(res, *rb, T, dev, vm=0.0, rng=rng)
            bt = {k: torch.cat([bt[k], bt2[k]]) for k in bt}
        with torch.autocast("cuda", torch.bfloat16):
            loss, st = train_loss(net, th, bt, a.P, w, S=a.S, KD=a.KD, pi_on=updates - u0 >= a.pi_warm)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
        opt.step()
        updates += 1
        cnt += 1
        for k, v in (st | {"g": float(gn), "loss": float(loss.detach()), "res_rows": float(len(bt["x"]) - len(sb[0]))}).items():
            acc[k] = acc.get(k, 0.0) + v
        now = time.time()
        if now - t_pub >= a.pub_every:
            save(run / "pub.pt")
            t_pub = now
        if now - t_log >= a.log_every:
            jsonl(run / "learn.jsonl", {"minutes": round((now - t0) / 60, 2), "updates": updates, "updates_per_s": round(cnt / (now - t_log), 2),
                                        "judged_rows": int(ring.meta[1]), "reserve_lives": int(res.meta[2]) if res is not None else 0} | {k: round(v / cnt, 5) for k, v in acc.items()})
            acc, cnt, t_log = {}, 0, now
        if a.keep_min and now - t_keep >= a.keep_min * 60:
            save(run / f"ckpt_u{updates}.pt")
            t_keep = now
    save(run / "net.pt", full=True)
    save(run / f"ckpt_u{updates}.pt")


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
        g = lambda k: torch.as_tensor(np.ascontiguousarray(np.swapaxes(getattr(ring, k)[rows][:, bs], 0, 1))).to(dev)
        keep = []
        with torch.autocast("cuda", torch.bfloat16):
            net(g("x"), g("a"), g("sc"), g("f"), keep=keep)
        for l, (k, v) in enumerate(keep):
            fresh.k[l][bs][:, :, slots] = k[:, :, -m:].to(fresh.k.dtype)
            fresh.v[l][bs][:, :, slots] = v[:, :, -m:].to(fresh.v.dtype)
    fresh.tick[slots] = torch.arange(cache.t - m, cache.t, device=fresh.tick.device)
    return fresh


def play(a):
    from couch.agent.one import MOVE, Cache, Frontier, Health, Pain, Ring, move_name, move_prior, plan, probs, reach, sample, schedules, step
    norm = torch.nn.functional.normalize
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    n, dev = a.envs, torch.device(a.device)
    learn = not a.frozen
    rng = np.random.default_rng(a.seed)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    net, s0 = load_net(a.ckpt, dev)
    th = TwoHot().to(dev)
    ring = Ring(a.cap if learn else n * 512, n)
    reserve = Ring(a.reserve, 1) if learn and a.reserve else None
    if reserve is not None and a.reserve_from:
        reserve.load(a.reserve_from)
        reserve.meta[2] = int(reserve.seg.max()) + 1
    procs = []
    if learn:
        arrays = ring.share()
        rarrays = reserve.share() if reserve is not None else None
        p = torch.multiprocessing.get_context("spawn").Process(target=learner, args=(vars(a), arrays, rarrays), daemon=True)
        p.start()
        procs.append(p)
    json.dump(vars(a) | {"init_updates": s0.get("updates")}, open(run / "config.json", "w"), indent=1)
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
    lives, scal = Lives(run, n), Scalars(n)
    s2 = thinker = None
    if learn and a.judge_every > 0:
        from couch.agent.s2 import S2
        from couch.agent.judge import BASE, DEV
        from couch.configs import load as game_config
        s2 = S2(model=a.judge_model, effort=a.judge_effort, log=run / "s2.jsonl", max_weekly=a.judge_cap, base=BASE, instructions=DEV, timeout=900.0, workers=8)
        (run / "rubrics").mkdir(parents=True, exist_ok=True)
        for q in sorted(Path(a.judge_rubric_dir).glob("stars*.json")) if a.judge_rubric_dir else []:
            if not (run / "rubrics" / q.name).exists():
                (run / "rubrics" / q.name).write_text(q.read_text())
        thinker = Thinker(a, run, ring, lives, s2, game_config("sm64")["brief"], counters.held if counters is not None else (lambda i: 0))
        thinker.res = reserve
    cache = Cache(net, n, dev)
    front = Frontier(a.front_cap)
    if a.frontier_from:
        front.load(a.frontier_from)
    front.refresh(net, dev)
    goal, t_goal, prac, t_anc = np.full(n, -1), np.zeros(n, int), np.zeros(n, int), np.zeros(n, int)
    anchor, level, phis = np.zeros(n, bool), np.full(n, np.inf), np.zeros(n)
    a_code, a_j, a_len, a_row, a_spot, a_born = np.full(n, -1), np.zeros(n, int), np.zeros(n, int), np.zeros(n, int), np.full(n, -1), np.zeros(n, int)
    a_phi0, a_peak, a_s = np.zeros(n), np.zeros(n), np.zeros((n, a.horizon, MOVE), np.uint8)
    prac_life, kinds_seen = {}, {}
    own = OwnPay(n, a.pay_win, a.pay_step)
    if thinker is not None:
        thinker.note = lambda i, life: front.note(prac_life.get((i, life)), ring)
    gx = np.zeros((n, *ring.x.shape[2:]), np.int8)
    gvec = torch.zeros(n, net.d, device=dev)
    mgoal = None
    mode = plan_mask(a.plan, n)
    since = np.full(n, CHUNK)
    blind = np.zeros(n, int)
    t, off = 0, ring.t
    stop_t = (lambda tt, wall: (a.hours and tt * n / 36000 >= a.hours) or (a.minutes and wall >= a.minutes * 60))
    prev_pad, prev_h, prev_kind = np.tile(NOPAD, (n, 1)), np.zeros(n, bool), np.zeros(n, np.uint8)
    frames = env.step(pads(prev_pad, n))
    t_wall = t_log = t_load = t_front = time.time()
    m_pub = 0
    acc = {"death": 0, "coin": 0, "star": 0, "pain": 0, "late": 0, "ticks": 0, "press": np.zeros(NB), "stick": np.zeros(STICK), "held": 0, "plans": 0, "spread": 0.0,
           "best_gap": 0.0, "w_max": 0.0, "gain": 0.0, "v": 0.0, "stuck": 0, "ignored": 0, "goals": 0, "reached": 0, "ret_timeout": 0, "ret_plans": 0, "rated_in": 0,
           "att": 0, "att_end": 0, "att_hit": 0, "att_terra": 0, "att_gain": 0.0, "advised": 0,
           "own_up": 0.0, "own_down": 0.0, "adv_head": 0, "adv_rows": 0}
    mrun = None
    pain_w = a.death_cost / 8.0

    def finish(i, r1, why):
        front.record(int(a_spot[i]), int(a_code[i]), int(i), int(a_row[i]), int(r1), float(a_peak[i] - a_phi0[i]), int(a_born[i]))
        acc["att_end"] += 1
        acc["att_hit"] += int(why == "hit")
        acc["att_gain"] += float(a_peak[i] - a_phi0[i])
        a_code[i] = -1

    def end(i, why):
        if learn and (thinker is None or a.own_pay or t - lives.start[i] < 10 * a.min_life):
            ring.judge(lives.start[i] + off, t + off - 1, int(i))
        lives.claim[i] = own.claim[i]
        lives.end(int(i), t, why)
        own.reset(int(i))

    try:
        while not stop_t(t, time.time() - t_wall):
            first = env.dones()
            tok, lives_seen, dark, events = senses(t, frames, first)
            tok_np = tok.cpu().numpy()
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
                    ok = ring.reward(e["a"] + off, e["body"], -a.death_cost, death=True) if learn else True
                    acc["late"] += int(not ok)
                    end(e["body"], "death")
                jsonl(run / "events.jsonl", {"kind": e["kind"], "tick": int(t)} | {k: (v.item() if isinstance(v, np.generic) else v) for k, v in e.items()})
            if counters is not None and senses.read is not None:
                rd = senses.read
                for i, tick, kind, c_ in counters.step(t, rd["coins"], rd["stars"], rd["shown"][:, 1] & ~np.asarray(dark, bool), dark):
                    v = a.coin_pay * c_ if kind == "coin" else a.star_pay
                    if learn:
                        ring.reward(tick + off, int(i), float(v), counter=True)
                    acc[kind] += c_
                    lives.paid[i] += v
                    if kind == "star":
                        jsonl(run / "events.jsonl", {"kind": "star", "tick": int(t), "body": int(i), "at": int(tick), "held": int(counters.star_ref[i])})
                        end(int(i), "star")
                        if thinker is not None:
                            thinker.book(int(counters.star_ref[i]))
            lost, back = pain.step(sensed, first, dark)
            for i in np.flatnonzero(lost):
                acc["pain"] += int(lost[i])
                if learn:
                    ring.reward(row - int(back[i]), int(i), -pain_w * float(lost[i]), pain=True)
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                h = step(net, cache, tok.to(torch.int8), torch.as_tensor(prev_pad, device=dev), torch.as_tensor(sc, device=dev), torch.as_tensor(first, device=dev))
                lg = net.pi(h).float()
                vt = net.values(h, th).min(-1).values.float()
                e_now = norm(net.gemb(tok.to(torch.int8)).float(), dim=-1)
                phi = net.prog(h).float()[:, 0]
            vt_np, phi_np = vt.cpu().numpy(), phi.cpu().numpy()
            lit_now = ~np.asarray(dark, bool)
            if t % 10 == 0 and lit_now.any() and front.ready:
                li = np.flatnonzero(lit_now)
                got = front.see(e_now[li], tok_np[li], phi_np[li], (np.asarray(counters.star_ref) if counters is not None else np.zeros(n))[li], t)
                np.add.at(lives.new, li[front.born[got] == t], 1)
            phis = np.where(np.asarray(first, bool), phi_np, 0.9 * phis + 0.1 * phi_np)
            if a.own_pay:
                for i, v in own(phis, lit_now):
                    lives.paid[i] += v
                    acc["own_up" if v > 0 else "own_down"] += abs(v)
                    if learn:
                        ring.reward(row, i, v)
                lives.claim[:] = own.claim
            live = a_code >= 0
            a_peak[live] = np.maximum(a_peak[live], phis[live])
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                close = net.gout(h, gvec)[..., NA:].float().softmax(-1)[:, :7].sum(-1)
            cos = (e_now * gvec).sum(-1)
            near, wide = ((cos >= front.delta) | (close >= 0.5)).cpu().numpy(), ((cos >= front.wide) | (close >= 0.5)).cpu().numpy()
            arrive = (goal >= 0) & ~anchor & (near | (phis >= level))
            np.add.at(front.hits, goal[arrive], 1)
            acc["reached"] += int(arrive.sum())
            for i in np.flatnonzero(arrive):
                gx[i], gvec[i] = tok_np[i], e_now[i]
            anchor[arrive], t_anc[arrive], near[arrive] = True, t, True
            late = (goal >= 0) & ~anchor & (t - t_goal >= 10 * a.return_max)
            acc["ret_timeout"] += int(late.sum())
            for i in np.flatnonzero(late):
                gx[i], gvec[i] = tok_np[i], e_now[i]
            anchor[late], t_anc[late], level[late], near[late], wide[late] = True, t, phis[late], True, True
            near |= anchor & (wide | (phis >= level - 1.0))
            prac[anchor & near] += 1
            done = np.asarray(first, bool) | (anchor & ((prac >= 10 * a.practise) | (t - t_anc >= 20 * a.practise))) | ((goal < 0) & (t - t_goal >= 10 * a.practise))
            for i in np.flatnonzero((done | (lost > 0)) & live):
                finish(i, row, "hit" if lost[i] > 0 and not done[i] else "cut")
            for i in np.flatnonzero(done):
                w_ = None
                if mode[i] and front.n:
                    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                        r_ = reach(net.gout(h[i:i + 1].expand(front.n, -1), front.e[:front.n])[..., NA:]).float().cpu().numpy()
                    w_ = r_ / max(float(r_.max()), 1e-9) + 1e-3
                g = front.pick(rng, w_) if mode[i] else -1
                goal[i], t_goal[i], prac[i], anchor[i], level[i] = g, t, 0, False, front.prog[g] - 0.5 if g >= 0 else np.inf
                if g >= 0:
                    front.tried(g)
                    gx[i], gvec[i] = front.x[g], front.e[g]
                    acc["goals"] += 1
            at = anchor & near
            toward = (goal >= 0) & ~at
            hp, held, kind = prev_pad.copy(), np.ones(n, bool), np.zeros(n, np.uint8)
            pp = np.zeros((n, NA), np.float16)
            fresh = ~mode & (rng.random(n) >= a.stick)
            if fresh.any():
                pa = sample(lg, gen).cpu().numpy()
                hp[fresh], held[fresh], kind[fresh] = pa[fresh], False, 5
                pp[fresh] = probs(lg).cpu().numpy()[fresh].astype(np.float16)
            due = mode & (since >= CHUNK)
            if due.any():
                for i in np.flatnonzero(due & (a_code >= 0) & (a_j >= a_len)):
                    finish(i, row, "end")
                live = a_code >= 0
                start, cont = due & at & ~live, due & live
                b_np = probs(lg).cpu().numpy()[:, STICK:] if start.any() else None
                terra = sorted({move_code(q) for qs in thinker.combos[-8:] for q in qs} - {0}) if thinker is not None else []
                for grp, how in ((start, "start"), (cont, "cont"), (due & toward & ~live, "back"), (due & (goal < 0) & ~live, "free")):
                    if not grp.any():
                        continue
                    ids = np.flatnonzero(grp)
                    idx = torch.as_tensor(ids, device=dev)
                    F, codes = None, []
                    if how == "start":
                        F = np.zeros((len(ids) * a.cands, a.horizon, MOVE), np.uint8)
                        spots = front.nearest(e_now[idx])
                        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                            ap = net.adv(h[idx]).float().softmax(-1).cpu().numpy()
                        for r_, i in enumerate(ids):
                            tm = front.advice(int(spots[r_]), e_now[i])
                            if not tm:
                                tm = [int(c) for c in np.argsort(-ap[r_])[:4] if c and ap[r_, c] >= a.adv_min]
                                acc["adv_head"] += int(bool(tm))
                            tm = tm or terra
                            c = front.choose(int(spots[r_]), move_prior(tm, b_np[i], rng, k=a.horizon), ring, rng, a.puct)
                            codes.append(c)
                            F[r_ * a.cands:(r_ + 1) * a.cands] = schedules(c, a.cands, a.horizon, rng)
                            acc["att"] += 1
                            acc["att_terra"] += int(c in tm)
                            kinds_seen[c] = kinds_seen.get(c, 0) + 1
                    elif how == "cont":
                        F = np.zeros((len(ids) * a.cands, a.horizon, MOVE), np.uint8)
                        for r_, i in enumerate(ids):
                            seg = a_s[i, a_j[i]:]
                            F[r_ * a.cands:(r_ + 1) * a.cands, :len(seg)] = seg
                    with torch.autocast("cuda", torch.bfloat16):
                        pad_p, tgt, pst = plan(net, th, h[idx], n=a.cands, k=a.horizon, kappa=a.kappa, m=mgoal if how == "back" else mrun, goal=gvec[idx] if how == "back" else None,
                                               gen=gen, force=None if F is None else torch.as_tensor(F, device=dev), pw=0.0 if how == "back" else a.pw)
                    hp[grp], held[grp], kind[grp] = pad_p.cpu().numpy(), False, {"start": 3, "cont": 3, "back": 2, "free": 1}[how]
                    if how == "back":
                        mgoal = pst["m"] if mgoal is None else 0.99 * mgoal + 0.01 * pst["m"]
                        acc["ret_plans"] += int(grp.sum())
                        continue
                    mrun = pst["m"] if mrun is None else 0.99 * mrun + 0.01 * pst["m"]
                    tg = tgt.float().cpu().numpy()
                    if F is not None:
                        tg[:, STICK:STICK + MOVE] = 0.05 + 0.9 * hp[grp][:, 1:1 + MOVE]
                    pp[grp] = tg.astype(np.float16)
                    acc["plans"] += int(grp.sum())
                    for key in ("spread", "best_gap", "w_max", "gain"):
                        acc[key] += pst[key] * int(grp.sum())
                    if how == "start":
                        pick = pst["pick"].cpu().numpy()
                        for r_, i in enumerate(ids):
                            a_s[i] = F[r_ * a.cands + pick[r_]]
                            pressed = np.flatnonzero(a_s[i].any(-1))
                            a_len[i] = min(a.horizon, (int(pressed[-1]) + 1 if len(pressed) else 0) + a.tail)
                            a_code[i], a_j[i], a_row[i], a_spot[i], a_born[i] = codes[r_], 0, row, spots[r_], front.born[spots[r_]]
                            a_phi0[i] = a_peak[i] = phis[i]
                            prac_life[(int(i), int(lives.lid[i]))] = int(spots[r_])
                a_j[start | cont] += 1
                since[due] = 0
            since += 1
            if learn:
                ring.pp[row % ring.c] = pp
            lives.vpeak = np.maximum(lives.vpeak, vt_np)
            acc["v"] += float(vt_np.mean())
            if thinker is not None:
                thinker.tick(t, frames)
                thinker.step(t, off)
                while thinker.rated:
                    i, rws, vls = thinker.rated.pop()
                    ok = [k for k, r_ in enumerate(rws) if ring.lo() <= r_ < ring.t and ring.lit[r_ % ring.c, i]]
                    if ok and front.ready:
                        rr = np.array([rws[k] for k in ok]) % ring.c
                        xs = np.ascontiguousarray(ring.x[rr, i])
                        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                            ee = norm(net.gemb(torch.as_tensor(xs, device=dev)).float(), dim=-1)
                        front.see(ee, xs, np.array([vls[k] for k in ok]) / 5.0, np.round(ring.sc[rr, i, 5].astype(np.float32) * 120), t, count=False)
                        acc["rated_in"] += len(ok)
                while thinker.advice:
                    i, life, r_, codes = thinker.advice.pop()
                    j = prac_life.get((i, life))
                    if j is None and front.ready and ring.lo() <= r_ < ring.t:
                        xs = np.ascontiguousarray(ring.x[r_ % ring.c, i][None])
                        rt_ = float(ring.rt[r_ % ring.c, i])
                        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                            ee = norm(net.gemb(torch.as_tensor(xs, device=dev)).float(), dim=-1)
                        j = int(front.see(ee, xs, np.array([rt_ / 5.0 if np.isfinite(rt_) else 0.0]), np.round(ring.sc[r_ % ring.c, i, 5:6].astype(np.float32) * 120), t, count=False)[0])
                    if j is not None:
                        front.advise(j, codes)
                        acc["advised"] += 1
                    if ring.lo() <= r_ < ring.t:
                        rows_ = np.arange(max(ring.lo(), r_ - 50), min(ring.t, r_ + 51))
                        rows_ = rows_[ring.lid[rows_ % ring.c, i] == ring.lid[r_ % ring.c, i]]
                        ring.adv[rows_ % ring.c, i] = (list(codes) + [-1] * 4)[:4]
                        acc["adv_rows"] += len(rows_)
            if archive is not None:
                archive.add(t, frames, hp, lives_seen, first)
            if stuck.any():
                env.restart(stuck)
                for i in np.flatnonzero(stuck):
                    jsonl(run / "events.jsonl", {"kind": "reset", "env": int(i), "tick": int(t), "why": "lives unreadable"})
            frames = env.step(pads(hp, n))
            telem.add(t, env.telem())
            prev_pad, prev_h, prev_kind = hp, held, kind
            acc["press"] += hp[:, 1:].sum(0)
            acc["held"] += int(held.sum())
            acc["stick"] += np.bincount(hp[:, 0], minlength=STICK)
            acc["ticks"] += n
            t += 1
            for p in procs:
                if not p.is_alive():
                    raise RuntimeError(f"the learner exited with code {p.exitcode}")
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
                if learn and time.time() - t_front >= 600:
                    front.save(run / "frontier.npz", ring)
                    t_front = time.time()
                t_load = time.time()
            if time.time() - t_log >= a.log_every:
                now = time.time()
                steps = max(acc["ticks"] // n, 1)
                pr = acc["stick"] / max(acc["stick"].sum(), 1)
                rowl = {"tick": t, "minutes": round((now - t_wall) / 60, 3), "body_hours": round(t * n / 36000, 4), "env_steps_per_s": round(acc["ticks"] / (now - t_log), 1),
                        "death": acc["death"], "coin": acc["coin"], "star": acc["star"], "pain_units": acc["pain"], "late": acc["late"], "stuck": acc["stuck"], "ignored": acc["ignored"],
                        "held": round(acc["held"] / max(acc["ticks"], 1), 4), "press": dict(zip(BUTTONS[:NB], (acc["press"] / max(acc["ticks"], 1)).round(4).tolist())),
                        "stick_entropy": round(float(-(pr[pr > 0] * np.log(pr[pr > 0])).sum()), 3), "v": round(acc["v"] / steps, 4), "plans": acc["plans"],
                        "plan_spread": round(acc["spread"] / max(acc["plans"], 1), 4), "plan_best_gap": round(acc["best_gap"] / max(acc["plans"], 1), 4),
                        "plan_w_max": round(acc["w_max"] / max(acc["plans"], 1), 4), "plan_gain": round(acc["gain"] / max(acc["plans"], 1), 4),
                        "own_pay": {"up": round(acc["own_up"], 2), "down": round(acc["own_down"], 2)}, "plan_m": None if mrun is None else round(mrun, 5), "lives": np.asarray(lives_seen).tolist()}
                rowl["front"] = {"n": front.n, "delta": round(front.delta, 4), "goals": acc["goals"], "reached": acc["reached"], "ret_timeout": acc["ret_timeout"],
                                 "returning": int(toward.sum()), "at_goal": int(at.sum()), "anchored": int(anchor.sum()), "ret_plans": acc["ret_plans"], "rated_in": acc["rated_in"], "advised": acc["advised"], "attempts": acc["att"], "att_ended": acc["att_end"],
                                 "att_hit": acc["att_hit"], "att_terra": acc["att_terra"], "att_gain": round(acc["att_gain"] / max(acc["att_end"], 1), 4),
                                 "moves": {move_name(c): k for c, k in sorted(kinds_seen.items(), key=lambda kv: -kv[1])[:6]}, "spots_tried": len(front.kinds), "spots_advised": len(front.moves),
                                 "adv_head": acc["adv_head"], "adv_rows": acc["adv_rows"],
                                 "top_prog": round(float(front.prog[:front.n].max()), 3) if front.n else None, "top_star": int(front.star[:front.n].max()) if front.n else 0}
                if thinker is not None:
                    rowl["thinker"] = dict(thinker.stats) | {"s2": s2.stats(), "bar": thinker.tbar.value(), "queue": len(thinker.queue),
                                                             "buttons": [BUTTONS[j] for j in np.flatnonzero(thinker.bias())]}
                jsonl(run / "log.jsonl", rowl)
                print(json.dumps(rowl), flush=True)
                t_log = now
                acc = {k: (np.zeros_like(v) if isinstance(v, np.ndarray) else 0 if isinstance(v, int) else 0.0) for k, v in acc.items()}
                kinds_seen = {}
            if (run / "STOP").exists():
                break
    finally:
        if procs:
            (run / "STOP_LEARN").touch()
        telem.flush()
        if archive is not None:
            archive.close()
        if thinker is not None:
            thinker.close()
        if s2 is not None:
            s2.close()
        env.close()
        for p in procs:
            p.join(900)
        front.save(run / "frontier.npz", ring)
        if learn:
            ring.save(run / "learner_replay.npz")
        if reserve is not None:
            reserve.save(run / "reserve.npz")
        json.dump({"ticks": t, "body_hours": round(t * n / 36000, 4), "ring_t": ring.t, "off": off}, open(run / "meta.json", "w"), indent=1)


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
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stick", type=float, default=0.75, help="policy bodies repeat their previous pad with this probability")
    ap.add_argument("--plan", default="all", choices=("all", "off"), help="every body plans, or none (the policy alone, for frozen reads)")
    ap.add_argument("--cands", type=int, default=64)
    ap.add_argument("--horizon", type=int, default=10, help="imagined chunks of 0.3 s per plan")
    ap.add_argument("--kappa", type=float, default=2.0, help="search sharpness: imagined score gaps are read in units of kappa times the agent's own typical spread")
    ap.add_argument("--restart-every", type=float, default=20.0)
    ap.add_argument("--saves", default="")
    ap.add_argument("--stuck", type=int, default=600)
    ap.add_argument("--reader", default=str(CORE / "senses" / "reader.pt"))
    ap.add_argument("--archive", type=int, default=0)
    ap.add_argument("--log-every", type=float, default=60.0)
    ap.add_argument("--pub-every", type=float, default=30.0)
    ap.add_argument("--keep-min", type=float, default=30.0)
    ap.add_argument("--cap", type=int, default=900_000)
    ap.add_argument("--reserve", type=int, default=200_000)
    ap.add_argument("--reserve-share", type=float, default=0.25)
    ap.add_argument("--reserve-from", default="")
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
    ap.add_argument("--sig", type=float, default=0.5)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--prog-w", type=float, default=1.0)
    ap.add_argument("--death-cost", type=float, default=0.0, help="a death ends the life and its pay; no extra charge (going for a new star dies more)")
    ap.add_argument("--coin-pay", type=float, default=0.1)
    ap.add_argument("--star-pay", type=float, default=50.0)
    ap.add_argument("--min-life", type=float, default=20.0)
    ap.add_argument("--tail", type=int, default=3, help="chunks of 0.3 s a practice move runs on after its last press, to see what it did")
    ap.add_argument("--puct", type=float, default=1.0, help="weight of the prior and count term when practice chooses its next move at a spot")
    ap.add_argument("--pw", type=float, default=1.0, help="weight of the imagined rise of the progress sense in the planner's score")
    ap.add_argument("--own-pay", type=int, default=1, help="pay every row by the change of the agent's own progress sense (Terra rates, it does not pay progress); lives train when they end")
    ap.add_argument("--pay-win", type=int, default=100, help="ticks in the median of the smoothed progress sense that own pay follows")
    ap.add_argument("--pay-step", type=float, default=0.5, help="own pay moves in steps of this many progress units (Terra's 0-100 scale / 5)")
    ap.add_argument("--adv-min", type=float, default=0.15, help="the advice head proposes a move at a spot without Terra's advice when it gives the move at least this probability")
    ap.add_argument("--practise", type=float, default=60.0, help="seconds of practice after reaching a frontier moment, then the next goal")
    ap.add_argument("--return-max", type=float, default=180.0, help="seconds allowed to get back to a frontier moment before practising where the body is")
    ap.add_argument("--front-cap", type=int, default=4096)
    ap.add_argument("--frontier-from", default="")
    ap.add_argument("--judge-every", type=float, default=120.0)
    ap.add_argument("--judge-review", type=int, default=24)
    ap.add_argument("--judge-frames", type=int, default=96)
    ap.add_argument("--judge-keep", type=float, default=1500.0)
    ap.add_argument("--judge-zoom", type=int, default=6)
    ap.add_argument("--judge-model", default="gpt-6.1-terra")
    ap.add_argument("--judge-effort", default="high")
    ap.add_argument("--judge-cap", type=float, default=98.0)
    ap.add_argument("--judge-rubric-dir", default=str(CORE / "terra" / "rubrics"))
    ap.add_argument("--bar-from", default=str(CORE / "terra" / "judge.jsonl"))
    ap.add_argument("--bar-need", type=int, default=24)
    ap.add_argument("--zoom-before", type=float, default=15.0)
    ap.add_argument("--zoom-after", type=float, default=5.0)
    ap.add_argument("--event-pay", type=float, default=1.0)
    ap.add_argument("--events-max", type=int, default=4)
    a = ap.parse_args(argv)
    if a.rt:
        raise SystemExit("the real-time fleet is not wired into one yet")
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
        p.add_argument("--keep-min", type=float, default=15.0)
        p.add_argument("--init", default="", help="continue a trained one network (its new parts start fresh)")
    e = sub.add_parser("eval", help="held-out gates: executed vs shuffled pads by horizon, prediction vs persistence, deaths, value, the parent's choices")
    e.add_argument("--ckpt", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--batches", type=int, default=16)
    e.add_argument("--shuffles", type=int, default=15)
    e.add_argument("--horizons", default="3,7,17")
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
