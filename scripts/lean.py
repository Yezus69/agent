import argparse
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from couch.agent import hud
from couch.agent.lean import GRID, HID, K, NB, NH, NX, STICK, Ledger, Net, Novelty, Place, entropy, extras, gae, kl, logp, sample

PAD8 = ("A", "B", "Z", "C_LEFT", "C_RIGHT", "C_UP", "C_DOWN", "START")
TOKENS = "/home/yezus/agent/runs/n5/start.pt"
LIVES = "/home/yezus/agent/runs/lab/Q2-C0b-lives/20261025-222753/lives_head.pt"
SCENE_C = 0.1252


class Senses:
    def __init__(self, n, dev, reader, place):
        from couch.agent.climb import Sense
        from couch.agent.replay import Tokens
        from couch.perception.encoder import Eyes
        self.n, self.dev = n, torch.device(dev)
        self.eyes = Eyes(self.dev, batch_size=n)
        self.tokens = Tokens().to(self.dev)
        self.tokens.load_state_dict({k[7:]: v for k, v in torch.load(TOKENS, map_location="cpu", weights_only=False)["net"].items() if k.startswith("tokens.")})
        self.reader = hud.Reader(reader, self.dev)
        self.lives = hud.Reader(LIVES, self.dev)
        p = torch.load(place, map_location="cpu", weights_only=False)
        self.place = Place().to(self.dev).eval()
        self.place.load_state_dict(p["place"])
        self.theta = float(p["theta"])
        self.sense = Sense(n, SCENE_C)

    @torch.no_grad()
    def __call__(self, t, frames, first):
        tok = self.tokens.encode(self.eyes(frames)[0])
        lum = frames[:, ::4, ::4].reshape(self.n, -1).mean(1)
        dark = (lum < 24) | (lum > 250)
        rd = self.reader(frames)
        rd["lives"] = self.lives(frames)["lives"]
        lives = np.where(dark, -1, rd["lives"])
        events = self.sense.step(t, dark, lives, tok.float().mean((1, 2)).cpu().numpy(), first)
        return tok, rd, dark, events, self.place(tok)


class Ring:
    def __init__(self, n, R):
        self.n, self.R = n, R
        self.x = np.zeros((R, n, *GRID, K), np.int8)
        self.ex = np.zeros((R, n, NX), np.float32)
        self.s = np.zeros((R, n), np.int64)
        self.b = np.zeros((R, n, NB), np.float32)
        self.k = np.zeros((R, n), np.float32)
        self.lp = np.zeros((R, n), np.float32)
        self.v = np.zeros((R, n, 2), np.float32)
        self.first = np.zeros((R, n), bool)
        self.h = np.zeros((R, n, HID), np.float32)
        self.re = np.zeros((R, n), np.float32)
        self.ri = np.zeros((R, n), np.float32)
        self.t, self.done = 0, 0

    def put(self, t, **kw):
        j = t % self.R
        self.re[j] = 0.0
        for k, v in kw.items():
            getattr(self, k)[j] = v
        self.t = t + 1

    def reward(self, tick, i, v):
        if self.done <= tick < self.t and tick > self.t - self.R:
            self.re[tick % self.R, i] += v
            return True
        return False

    def take(self, s0, T):
        rows = (s0 + np.arange(T)) % self.R
        nxt = (s0 + T) % self.R
        out = {k: getattr(self, k)[rows] for k in ("x", "ex", "s", "b", "k", "lp", "v", "first", "re", "ri")}
        out["h0"] = self.h[rows[0]]
        out["v_boot"], out["first_boot"] = self.v[nxt], self.first[nxt]
        return out


def shared_slots(S, T, n):
    spec = {"x": ((T, n, *GRID, K), torch.int8), "ex": ((T, n, NX), torch.float32), "s": ((T, n), torch.int64), "b": ((T, n, NB), torch.float32), "k": ((T, n), torch.float32),
            "lp": ((T, n), torch.float32), "v": ((T, n, 2), torch.float32), "first": ((T, n), torch.bool), "re": ((T, n), torch.float32), "ri": ((T, n), torch.float32),
            "h0": ((n, HID), torch.float32), "v_boot": ((n, 2), torch.float32), "first_boot": ((n,), torch.bool)}
    return [{k: torch.zeros(s, dtype=d).share_memory_() for k, (s, d) in spec.items()} for _ in range(S)]


def publish(net, path, updates):
    tmp = Path(str(path) + ".tmp")
    torch.save({"net": net.state_dict(), "updates": updates}, tmp)
    os.replace(tmp, path)


class RMS:
    def __init__(self):
        self.mean, self.var, self.count = 0.0, 1.0, 1e-4

    def update(self, x):
        m, v, c = float(np.mean(x)), float(np.var(x)), x.size
        d, tot = m - self.mean, self.count + c
        self.mean += d * c / tot
        self.var = (self.var * self.count + v * c + d * d * self.count * c / tot) / tot
        self.count = tot


def surgery(net, mb, stats):
    xs, ex, h0, first, s, b, k = mb
    acts = {}
    hooks = [m.register_forward_hook(lambda mod, i, o, name=name: acts.__setitem__(name, o.detach())) for name, m in (("trunk", net.trunk), ("inp", net.inp))]
    with torch.no_grad():
        logits, v, H = net.seq(xs, ex, h0, first)
    for hk in hooks:
        hk.remove()
    out = {}
    for name, a in list(acts.items()) + [("gru", H)]:
        a = a.float().reshape(-1, a.shape[-1])
        sd = a.std(0)
        out[f"dead_{name}"] = round(float((sd < 1e-3).float().mean()), 4)
        out[f"sat_{name}"] = round(float((a.abs() > 0.99).float().mean()), 4) if name == "gru" else round(float((a.abs().mean(0) > 10).float().mean()), 4)
    lp = logp(logits, s, b, k, first)
    perm = torch.randperm(s.numel(), device=s.device)
    lps = logp(logits, s.flatten()[perm].reshape(s.shape), b.reshape(-1, NB)[perm].reshape(b.shape), k.flatten()[perm].reshape(k.shape), first)
    out["policy_specificity"] = round(float((lp - lps).mean()), 4)
    return out


class Rehearsal:
    def __init__(self, path, dev, seqs=2048, T=64, seed=0):
        rng = np.random.default_rng(seed)
        z = np.load(path)
        f, a, t = z["f"], z["a"], int(z["t"])
        c, n = f.shape
        order = np.arange(max(0, t - c), t) % c
        i = rng.integers(n, size=seqs)
        j = rng.integers(0, len(order) - T - 1, size=seqs)
        rows = order[(j[:, None] + np.arange(T + 1)[None]) % len(order)]
        x = z["x"]
        self.x = torch.as_tensor(x[rows[:, :T], i[:, None]])
        del x
        aa = a[rows, i[:, None]].astype(np.int64)
        first = f[rows[:, :T], i[:, None]].copy()
        first[:, 0] = True
        ex = np.zeros((seqs, T, NX), np.float32)
        for q in range(T):
            ex[:, q] = extras(aa[:, q, 0], (aa[:, q, 1:1 + NB] > 0).astype(np.float32), np.zeros((seqs, NH), np.float32), first[:, q])
        self.ex, self.first, self.dev, self.rng = torch.as_tensor(ex), torch.as_tensor(first), dev, rng

    def sample(self, B):
        k = torch.as_tensor(self.rng.integers(len(self.x), size=B))
        return self.x[k].to(self.dev), self.ex[k].to(self.dev), self.first[k].to(self.dev)


def learner(cfg, slots, full, free):
    a = argparse.Namespace(**cfg)
    dev = torch.device(a.learn_device)
    torch.cuda.set_device(dev)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    run = Path(a.run)
    net = Net().to(dev)
    opt = torch.optim.Adam(net.parameters(), a.lr, eps=1e-5)
    rms, updates = RMS(), 0
    own = run / "learner.pt"
    src = own if own.exists() else Path(a.init)
    s = torch.load(src, map_location=dev, weights_only=False)
    net.load_state_dict(s["net"])
    if "opt" in s:
        opt.load_state_dict(s["opt"])
        rms.mean, rms.var, rms.count = s["rms"]
        updates = s["updates"]
    anchor = Net().to(dev).eval().requires_grad_(False)
    anchor.load_state_dict(torch.load(a.anchor, map_location=dev, weights_only=False)["net"])
    reh = Rehearsal(a.rehearse, dev) if a.rehearse and a.kl_anchor > 0 else None
    t0, t_keep, t_log = time.time(), time.time(), 0.0
    stats, js, probe, last_w = {}, [], None, {}
    while not (run / "STOP_LEARN").exists():
        try:
            js.append(full.get(timeout=1.0))
        except queue.Empty:
            continue
        if len(js) < a.seg_per_update:
            continue
        B = {k: torch.cat([slots[j][k] for j in js], 0 if k in ("h0", "v_boot", "first_boot") else 1).to(dev) for k in slots[js[0]]}
        torch.cuda.synchronize(dev)
        for j in js:
            free.put(j)
        js = []
        re, ri, v, first = B["re"].cpu().numpy(), B["ri"].cpu().numpy(), B["v"].cpu().numpy(), B["first"].cpu().numpy()
        vb, fb = B["v_boot"].cpu().numpy(), B["first_boot"].cpu().numpy()
        disc, rets = np.zeros(re.shape[1]), []
        for t in range(len(ri)):
            disc = disc * a.gamma_int * (~first[t]) + ri[t]
            rets.append(disc.copy())
        rms.update(np.array(rets))
        rin = ri / np.sqrt(rms.var + 1e-8)
        A_e = gae(re, v[..., 0], first, a.gamma, a.lam, vb[:, 0], fb)
        A_i = gae(rin, v[..., 1], first, a.gamma_int, a.lam, vb[:, 1], fb)
        R_e, R_i = A_e + v[..., 0], A_i + v[..., 1]
        A = a.c_ext * A_e + a.c_int * A_i
        A = (A - A.mean()) / (A.std() + 1e-8)
        tens = lambda z: torch.as_tensor(z, device=dev, dtype=torch.float32).transpose(0, 1).contiguous()
        At, Ret, Rit = tens(A), tens(R_e), tens(R_i)
        xs, ex, s_, b_, k_ = (B[k].transpose(0, 1).contiguous() for k in ("x", "ex", "s", "b", "k"))
        lp_old, fst = B["lp"].transpose(0, 1).contiguous(), B["first"].transpose(0, 1).contiguous()
        h0 = B["h0"]
        n = xs.shape[0]
        warm = updates < a.warm
        kls, clips, pgs, vls, ents, kas, krs = [], [], [], [], [], [], []
        gnorm = {}
        for ep in range(a.epochs):
            perm = torch.randperm(n, device=dev)
            for q in range(0, n, a.mb):
                idx = perm[q:q + a.mb]
                logits, vp, H = net.seq(xs[idx], ex[idx], h0[idx], fst[idx])
                if warm:
                    vp = net.v(H.detach())
                lp = logp(logits, s_[idx], b_[idx], k_[idx], fst[idx])
                ratio = (lp - lp_old[idx]).exp()
                adv = At[idx]
                pg = -torch.min(ratio * adv, ratio.clamp(1 - a.clip, 1 + a.clip) * adv).mean()
                vl = 0.5 * ((vp[..., 0] - Ret[idx]) ** 2).mean() + 0.5 * ((vp[..., 1] - Rit[idx]) ** 2).mean()
                hs, hb, hk, new = entropy(logits, fst[idx])
                ent = (a.ent_s * new * hs + a.ent_b * new * hb + a.ent_k * hk).mean()
                loss = a.c_v * vl + (0.0 if warm else 1.0) * (pg - ent)
                if a.kl_anchor > 0:
                    with torch.no_grad():
                        la = anchor.seq(xs[idx], ex[idx], h0[idx], fst[idx])[0]
                    ka = kl(logits, la, fst[idx]).mean()
                    loss = loss + a.kl_anchor * ka
                    kas.append(float(ka))
                    if reh is not None:
                        xr, er, fr = reh.sample(a.reh_batch)
                        zr = torch.zeros(len(xr), HID, device=dev)
                        lr_r = net.seq(xr, er, zr, fr)[0]
                        with torch.no_grad():
                            la_r = anchor.seq(xr, er, zr, fr)[0]
                        kr = kl(lr_r, la_r, fr)[:, 16:].mean()
                        loss = loss + a.kl_anchor * kr
                        krs.append(float(kr))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if ep == 0 and q == 0 and updates % a.surgery_every == 0:
                    for name, mod in (("trunk", net.trunk), ("inp", net.inp), ("gru", net.gru), ("pi", net.pi), ("v", net.v)):
                        gnorm[f"g_{name}"] = round(float(torch.sqrt(sum((p.grad.float() ** 2).sum() for p in mod.parameters() if p.grad is not None))), 5)
                torch.nn.utils.clip_grad_norm_(net.parameters(), a.max_grad)
                opt.step()
                with torch.no_grad():
                    lr_ = lp - lp_old[idx]
                    kls.append(float(((lr_.exp() - 1) - lr_).mean()))
                    clips.append(float(((ratio - 1).abs() > a.clip).float().mean()))
                    pgs.append(float(pg))
                    vls.append(float(vl))
                    ents.append(float(hs.mean()))
            if not warm and np.mean(kls[-max(1, n // a.mb):]) > a.kl_stop:
                break
        updates += 1
        publish(net, run / "pub.pt", updates)
        if probe is None:
            probe = tuple(z[:16].clone() for z in (xs, ex, h0, fst))
        if updates % a.surgery_every == 0:
            with torch.no_grad():
                pk = float(torch.sigmoid(net.seq(xs[:8], ex[:8], h0[:8], fst[:8])[0][..., -1]).mean())
                pl, pv, _ = net.seq(*probe)
                ph = entropy(pl, probe[3])[0]
            idx = torch.arange(min(8, n), device=dev)
            st = surgery(net, (xs[idx], ex[idx], h0[idx], fst[idx], s_[idx], b_[idx], k_[idx]), stats)
            ev = lambda y, p: round(float(1 - np.var(y - p) / (np.var(y) + 1e-8)), 4)
            sd_e = float(A_e.std()) + 1e-8

            def before(mask, k=10):
                ix = np.argwhere(mask)
                return round(float(np.mean([A_e[max(0, t - k):t + 1, i].mean() for t, i in ix]) / sd_e), 3) if len(ix) else None
            upd = {}
            for name, mod in (("trunk", net.trunk), ("inp", net.inp), ("gru", net.gru), ("pi", net.pi), ("v", net.v)):
                w = torch.cat([p.detach().flatten().float() for p in mod.parameters()])
                if name in last_w:
                    upd[f"upd_{name}"] = round(float((w - last_w[name]).norm() / (last_w[name].norm() + 1e-8)), 6)
                last_w[name] = w.clone()
            row = {"phase": "surgery", "updates": updates, "minutes": round((time.time() - t0) / 60, 2), **gnorm, **upd, **st, "p_keep": round(pk, 4),
                   "ev_ext": ev(R_e, v[..., 0]), "ev_int": ev(R_i, v[..., 1]), "adv_ext_std": round(float(A_e.std()), 5), "adv_int_std": round(float(A_i.std()), 5),
                   "probe_v_ext": round(float(pv[..., 0].mean()), 4), "probe_v_int": round(float(pv[..., 1].mean()), 4), "probe_ent_stick": round(float(ph.mean()), 4),
                   "adv_before_coin": before(re > 0), "adv_before_death": before(re < -0.5), "coins_in_batch": int((re > 0).sum()), "deaths_in_batch": int((re < -0.5).sum())}
            with open(run / "learn.jsonl", "a") as fh:
                fh.write(json.dumps(row) + "\n")
        if time.time() - t_log >= 30:
            row = {"phase": "learn", "updates": updates, "minutes": round((time.time() - t0) / 60, 2), "warm": warm, "kl": round(float(np.mean(kls)), 5), "clip": round(float(np.mean(clips)), 4),
                   "pg": round(float(np.mean(pgs)), 5), "vloss": round(float(np.mean(vls)), 5),
                   "kl_anchor_live": round(float(np.mean(kas)), 5) if kas else None, "kl_anchor_rehearsal": round(float(np.mean(krs)), 5) if krs else None, "ent_stick": round(float(np.mean(ents)), 4), "re_sum": round(float(re.sum()), 3),
                   "re_pos": int((re > 0).sum()), "re_neg": int((re < 0).sum()), "ri_mean": round(float(ri.mean()), 5), "ri_std_run": round(float(np.sqrt(rms.var)), 4),
                   "v_ext_mean": round(float(v[..., 0].mean()), 4), "v_int_mean": round(float(v[..., 1].mean()), 4), "ret_ext_mean": round(float(R_e.mean()), 4), "epochs_done": len(kls) * a.mb // max(n, 1)}
            with open(run / "learn.jsonl", "a") as fh:
                fh.write(json.dumps(row) + "\n")
            t_log = time.time()
        if a.keep_min and time.time() - t_keep >= a.keep_min * 60:
            torch.save({"net": net.state_dict(), "updates": updates}, run / f"ckpt_u{updates}.pt")
            t_keep = time.time()
    torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "rms": (rms.mean, rms.var, rms.count), "updates": updates}, own)
    publish(net, run / "pub.pt", updates)


class Writer:
    def __init__(self, run, name, rows=600):
        self.dir, self.rows, self.buf, self.k0, self.threads = Path(run) / name, rows, [], 0, []
        self.dir.mkdir(parents=True, exist_ok=True)

    def add(self, t, row):
        if not self.buf:
            self.k0 = t
        self.buf.append(row)
        if len(self.buf) >= self.rows:
            self.flush()

    def flush(self):
        if self.buf:
            buf, k0, self.buf = self.buf, self.k0, []
            np.savez(self.dir / f"t{k0:08d}.npz", **{k: np.stack([r[k] for r in buf]) for k in buf[0]})


class Frames:
    def __init__(self, run, every=10, size=(256, 192)):
        self.dir, self.every, self.size, self.buf, self.threads = Path(run) / "frames", every, size, [], []
        self.dir.mkdir(parents=True, exist_ok=True)

    def add(self, t, frames):
        if t % self.every == 0:
            self.buf.append((t, [cv2.resize(f, self.size, interpolation=cv2.INTER_AREA) for f in frames]))
            if len(self.buf) >= 60:
                self.flush()

    def flush(self):
        if self.buf:
            buf, self.buf = self.buf, []
            th = threading.Thread(target=self._write, args=(buf,), daemon=True)
            th.start()
            self.threads = [x for x in self.threads if x.is_alive()] + [th]

    def _write(self, buf):
        jp = [cv2.imencode(".jpg", np.ascontiguousarray(f[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 85])[1] for _, fs in buf for f in fs]
        n = len(buf[0][1])
        np.savez(self.dir / f"f{buf[0][0]:08d}.npz", jpg=np.concatenate(jp), off=np.cumsum([0] + [len(j) for j in jp]), tick=np.repeat([t for t, _ in buf], n), body=np.tile(np.arange(n), len(buf)))

    def close(self):
        self.flush()
        for th in self.threads:
            th.join()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--init", default="", help="warm-start checkpoint (net weights) when the run has no learner.pt")
    ap.add_argument("--reader", required=True)
    ap.add_argument("--place", required=True)
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--shards", type=int, default=8)
    ap.add_argument("--minutes", type=float, default=0.0)
    ap.add_argument("--hours", type=float, default=0.0, help="stop after this many body-hours")
    ap.add_argument("--frozen", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--learn-device", default="cuda:0")
    ap.add_argument("--gpus", default="2")
    ap.add_argument("--restart-every", type=float, default=10.0, help="game-minutes between game restarts (H4 power cycle, save kept)")
    ap.add_argument("--seg", type=int, default=64)
    ap.add_argument("--look", type=int, default=150, help="ticks a segment waits for late senses (deaths are read after the fade)")
    ap.add_argument("--slots", type=int, default=6)
    ap.add_argument("--seg-per-update", type=int, default=2, help="segments (each 64 ticks of every body) per PPO update")
    ap.add_argument("--coin", type=float, default=0.2)
    ap.add_argument("--star", type=float, default=20.0)
    ap.add_argument("--death", type=float, default=2.0)
    ap.add_argument("--gamma", type=float, default=0.999)
    ap.add_argument("--gamma-int", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--c-ext", type=float, default=1.0)
    ap.add_argument("--c-int", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--mb", type=int, default=16, help="bodies per minibatch (each a whole segment)")
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--c-v", type=float, default=0.5)
    ap.add_argument("--ent-s", type=float, default=0.0)
    ap.add_argument("--ent-b", type=float, default=0.0)
    ap.add_argument("--ent-k", type=float, default=0.0)
    ap.add_argument("--max-grad", type=float, default=0.5)
    ap.add_argument("--kl-stop", type=float, default=0.02)
    ap.add_argument("--warm", type=int, default=40, help="first learner updates train only the value heads")
    ap.add_argument("--anchor", default="", help="frozen policy the learner is held near by a KL penalty (default: --init)")
    ap.add_argument("--kl-anchor", type=float, default=0.5, help="weight of KL(policy || anchor) on live batches and on rehearsal batches of stored own play")
    ap.add_argument("--rehearse", default="/home/yezus/agent/runs/lab/Q4-pay/20261031-035531/learn/learner_replay.npz", help="stored own play whose states keep the anchor KL when live play no longer visits them")
    ap.add_argument("--reh-batch", type=int, default=8)
    ap.add_argument("--surgery-every", type=int, default=25)
    ap.add_argument("--keep-min", type=float, default=0.0)
    ap.add_argument("--pub-check", type=float, default=2.0)
    ap.add_argument("--log-every", type=float, default=60.0)
    ap.add_argument("--frames", type=int, default=1)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    dev = torch.device(a.device)
    torch.cuda.set_device(dev)
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    for f in ("STOP", "STOP_LEARN"):
        (run / f).unlink(missing_ok=True)
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    n = a.envs
    net = Net().to(dev).eval()
    pub = run / "pub.pt"
    src = pub if pub.exists() and not a.frozen else Path(a.init)
    s0 = torch.load(src, map_location=dev, weights_only=False)
    net.load_state_dict(s0["net"])
    if not a.frozen and not pub.exists():
        publish(net, pub, int(s0.get("updates", 0)))
    senses = Senses(n, dev, a.reader, a.place)
    nov = Novelty(n, theta=senses.theta, device=dev)
    led = Ledger(n, coin=a.coin, star=a.star)
    actor = run / "actor.pt"
    if actor.exists() and not a.frozen:
        st = torch.load(actor, map_location="cpu", weights_only=False)
        nov.load(st["novelty"])
        led.load(st["ledger"])
    json.dump(vars(a) | {"source": str(src), "params": sum(p.numel() for p in net.parameters())}, open(run / "config.json", "a"), indent=1)
    from couch.adapter.fleet import make
    env = make(n, run / "sims", a.seed, shards=a.shards, buttons=PAD8, gpus=tuple(int(g) for g in a.gpus.split(",")), restart_every=round(a.restart_every * 600))
    proc, slots = None, None
    if not a.frozen:
        ctx = torch.multiprocessing.get_context("spawn")
        slots = shared_slots(a.slots, a.seg, n)
        full, free = ctx.Queue(), ctx.Queue()
        for j in range(a.slots):
            free.put(j)
        cfg = vars(a) | {"init": str(src), "anchor": a.anchor or a.init}
        proc = ctx.Process(target=learner, args=(cfg, slots, full, free), daemon=True)
        proc.start()
    ring = Ring(n, a.seg + a.look + 64)
    telem, sensed = Writer(run, "telem"), Writer(run, "sensed")
    frames_w = Frames(run) if a.frames else None
    h = torch.zeros(n, HID, device=dev)
    prev_s, prev_b = np.full(n, 12, np.int64), np.zeros((n, NB), np.float32)
    pads = np.zeros((n, 1 + len(PAD8)), np.int64)
    pads[:, 0] = 12
    frames = env.step(pads)
    t, t0, t_log, t_pub, m_pub = 0, time.time(), time.time(), time.time(), pub.stat().st_mtime_ns if pub.exists() else 0
    seg0 = 0
    fresh = lambda: {"ticks": 0, "deaths": 0, "gameovers": 0, "coins": 0, "coin_events": 0, "stars": 0, "late": 0, "ri": 0.0, "new_cells": 0, "press": np.zeros(NB), "keep": 0.0, "dark": 0, "segments": 0, "wait_s": 0.0, "ms": np.zeros(5)}
    acc = fresh()
    stop = lambda: (a.minutes and time.time() - t0 >= a.minutes * 60) or (a.hours and t * n / 36000 >= a.hours) or (run / "STOP").exists()
    try:
        while not stop():
            first = env.dones()
            c0 = time.perf_counter()
            tok, rd, dark, events, e = senses(t, frames, first)
            c1 = time.perf_counter()
            restart = np.zeros(n, bool)
            for ev in events:
                if ev["kind"] == "death":
                    i = ev["body"]
                    ok = ring.reward(ev["a"] - 1, i, -a.death)
                    acc["deaths"] += 1
                    acc["late"] += int(not ok)
                    nov.reset(i)
                    if ev.get("gameover"):
                        restart[i] = True
                        acc["gameovers"] += 1
                    with open(run / "events.jsonl", "a") as fh:
                        fh.write(json.dumps({"tick": t, "body": int(i), "kind": "death", "at": int(ev["a"]) - 1, "gameover": bool(ev.get("gameover")), "written": bool(ok)}) + "\n")
            for i in np.flatnonzero(first):
                nov.reset(i)
            shown = rd["shown"][:, 1] & ~dark
            for i, tick, kind, v, cnt in led.step(t, rd["coins"], rd["stars"], shown, dark):
                ok = ring.reward(tick, i, v)
                acc["late"] += int(not ok)
                acc["coins" if kind == "coin" else "stars"] += cnt
                acc["coin_events"] += kind == "coin"
                if kind == "star":
                    with open(run / "events.jsonl", "a") as fh:
                        fh.write(json.dumps({"tick": t, "body": int(i), "kind": "star", "at": int(tick), "count": int(led.star_ref[i]), "written": bool(ok)}) + "\n")
            made = nov.made
            ri, cell = nov.step(e, ~dark)
            c2 = time.perf_counter()
            acc["new_cells"] += nov.made - made
            lives = rd["lives"]
            hudf = np.stack([np.where(lives >= 0, lives / 8.0, 0.0), np.where(shown & (rd["coins"] >= 0), rd["coins"] / 100.0, 0.0), np.where(rd["stars"] >= 0, rd["stars"] / 120.0, 0.0),
                             shown.astype(np.float32), dark.astype(np.float32)], 1).astype(np.float32)
            ex = extras(prev_s, prev_b, hudf, first)
            ft = torch.as_tensor(first, device=dev)
            with torch.no_grad():
                h_before = h
                h, logits, v = net.step(tok, torch.as_tensor(ex, device=dev), h, ft)
                s, b, k = sample(logits, ft)
                lp = logp(logits, s, b, k, ft)
            s, b, k = s.cpu().numpy(), b.cpu().numpy(), k.cpu().numpy()
            keep = k > 0.5
            prev_s = np.where(keep, prev_s, s)
            prev_b = np.where(keep[:, None], prev_b, b)
            ring.put(t, x=tok.cpu().numpy(), ex=ex, s=s, b=b, k=k, lp=lp.cpu().numpy(), v=v.float().cpu().numpy(), first=first, h=h_before.cpu().numpy(), ri=ri)
            if proc is not None and t >= seg0 + a.seg + a.look:
                w0 = time.time()
                while True:
                    try:
                        j = free.get(timeout=5.0)
                        break
                    except queue.Empty:
                        if not proc.is_alive():
                            raise RuntimeError(f"learner exited with code {proc.exitcode}")
                seg = ring.take(seg0, a.seg)
                for kk, vv in seg.items():
                    slots[j][kk].copy_(torch.as_tensor(vv))
                full.put(j)
                ring.done = seg0 + a.seg
                seg0 += a.seg
                acc["segments"] += 1
                acc["wait_s"] += time.time() - w0
            pads[:, 0] = prev_s
            pads[:, 1:1 + NB] = prev_b.astype(np.int64)
            pads[:, 1 + NB:] = 0
            if restart.any():
                env.restart(restart)
            c3 = time.perf_counter()
            frames = env.step(pads)
            c4 = time.perf_counter()
            tel = env.telem()
            telem.add(t, {"level": tel["level"].astype(np.int16), "pos": np.stack([tel["x"], tel["y"], tel["z"]], 1).astype(np.float32), "health": tel["health"].astype(np.int16) if "health" in tel.dtype.names else np.zeros(n, np.int16),
                          "stars": tel["stars"].astype(np.int16)})
            sensed.add(t, {"lives": rd["lives"].astype(np.int16), "coins": rd["coins"].astype(np.int16), "stars": rd["stars"].astype(np.int16), "shown": shown, "dark": dark, "ri": ri, "cell": cell.astype(np.int32),
                           "first": np.asarray(first, bool), "stick": prev_s.astype(np.int8), "buttons": prev_b.astype(np.uint8), "keep": keep, "v": v.float().cpu().numpy().astype(np.float16)})
            if frames_w is not None:
                frames_w.add(t, frames)
            acc["ticks"] += n
            acc["ms"] += 1000 * np.array([c1 - c0, c2 - c1, c3 - c2, c4 - c3, time.perf_counter() - c4])
            acc["ri"] += float(ri.sum())
            acc["press"] += prev_b.sum(0)
            acc["keep"] += float(keep.sum())
            acc["dark"] += int(dark.sum())
            t += 1
            if proc is not None and time.time() - t_pub >= a.pub_check:
                t_pub = time.time()
                if not proc.is_alive():
                    raise RuntimeError(f"learner exited with code {proc.exitcode}")
                m = pub.stat().st_mtime_ns
                if m != m_pub:
                    m_pub = m
                    net.load_state_dict(torch.load(pub, map_location=dev, weights_only=False)["net"])
            if time.time() - t_log >= a.log_every:
                now = time.time()
                row = {"tick": t, "minutes": round((now - t0) / 60, 2), "body_hours": round(t * n / 36000, 3), "steps_per_s": round(acc["ticks"] / (now - t_log), 1),
                       "deaths": acc["deaths"], "gameovers": acc["gameovers"], "coins": acc["coins"], "coin_events": acc["coin_events"], "stars": acc["stars"], "late": acc["late"],
                       "ri_per_body_min": round(acc["ri"] / max(acc["ticks"], 1) * 600, 3), "new_cells": acc["new_cells"], "cells": nov.k,
                       "press": dict(zip(("A", "B", "Z", "CL", "CR"), (acc["press"] / max(acc["ticks"], 1)).round(4).tolist())), "keep": round(acc["keep"] / max(acc["ticks"], 1), 4),
                       "dark": round(acc["dark"] / max(acc["ticks"], 1), 4), "segments": acc["segments"], "wait_s": round(acc["wait_s"], 2),
                       "ms_per_tick": dict(zip(("senses", "novelty_ledger", "policy_ring", "env", "logs"), (acc["ms"] / max(acc["ticks"] // n, 1)).round(2).tolist())),
                       "lives": rd["lives"].tolist(), "stars_read": rd["stars"].tolist(), "star_ref": led.star_ref.tolist(), "level": tel["level"].tolist()}
                with open(run / "log.jsonl", "a") as fh:
                    fh.write(json.dumps(row) + "\n")
                print(json.dumps({k: v for k, v in row.items() if k not in ("lives", "stars_read", "star_ref", "level")}), flush=True)
                t_log, acc = now, fresh()
    finally:
        if proc is not None:
            (run / "STOP_LEARN").touch()
        telem.flush()
        sensed.flush()
        if frames_w is not None:
            frames_w.close()
        env.close()
        if proc is not None:
            proc.join(600)
        if not a.frozen:
            torch.save({"novelty": nov.state(), "ledger": led.state(), "ticks": t}, actor)
    json.dump({"ticks": t, "body_hours": round(t * n / 36000, 3), "cells": nov.k}, open(run / "meta.json", "w"), indent=1)


if __name__ == "__main__":
    if not {"-h", "--help"} & set(sys.argv) and f"/runs/lab/{os.environ.get('LAB_CARD', '-')}/" not in str(Path(__file__).resolve()):
        raise SystemExit("start this with scripts/lab.py launch <card> (AGENTS.md, protocol 2)")
    main()
