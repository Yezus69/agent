import argparse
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
from couch.agent.one import CHUNK, NA, NSC, STICK, Net, TwoHot, fetch, pad32, policy, publish, symlog, train_loss, windows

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
        self.pain = -np.asarray(z["pain"], np.float32) if "pain" in z.files else np.zeros((self.c, self.n), np.float32)
        self.sc = np.asarray(z["sc"])[..., SC_KEEP].astype(np.float16) if "sc" in z.files else np.zeros((self.c, self.n, NSC), np.float16)
        self.lit = np.ones((self.c, self.n), bool)
        self.lid = np.zeros((self.c, self.n), np.int32)
        self.rt = np.full((self.c, self.n), np.nan, np.float16)
        self.pp = np.load(pp) if pp else np.zeros((self.c, self.n, NA), np.float16)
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
            s, b = windows(rings[i], rng, B, T, bodies=bodies)
            q.put(fetch(rings[i], s, b, T, "cpu"))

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
    net = Net(a.size, ctx=a.ctx).to(dev).to(memory_format=torch.channels_last)
    th = TwoHot().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01, eps=1e-6)
    w = {"rec": 1.0, "cons": 1.0, "dec": 1.0, "v": 1.0, "rew": 1.0, "dead": 1.0, "pain": 1.0, "prog": 0.0, "imag": 1.0, "kl": a.kl}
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
    s = torch.load(path, map_location=dev, weights_only=False)
    net = Net(s["cfg"]["size"], ctx=s["cfg"]["ctx"]).to(dev)
    net.load_state_dict(s["net"])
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
        name = Path(path).parts[-3]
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


def main():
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
