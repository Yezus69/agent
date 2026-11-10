import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent import far


class Stream:
    def __init__(self, run, dev, keep):
        self.run, self.dev, self.keep, self.seen, self.parts, self.wait = Path(run), dev, keep, set(), [], None
        self.at, self.T = np.zeros(1, np.int64), 0

    def window(self, t, L, b):
        k = int(np.searchsorted(self.at, t, "right")) - 1
        xs, rs, ls = [], [], []
        while L > 0:
            x, r, live, _ = self.parts[k]
            o = t - int(self.at[k])
            m = min(L, len(x) - o)
            xs.append(x[o:o + m, b])
            rs.append(r[o:o + m, b])
            ls.append(live[o:o + m, b])
            t, L, k = t + m, L - m, k + 1
        return torch.cat(xs).float(), torch.cat(rs), torch.cat(ls)

    def poll(self):
        fs = [f for f in far.chunks(self.run) if f not in self.seen]
        got = False
        for f in fs:
            try:
                with np.load(f) as z:
                    c = {k: z[k] for k in ("h", "lid", "peak", "phis", "pay")} | {"t0": int(f.stem[1:])}
            except Exception:
                break
            self.seen.add(f)
            if self.wait is not None:
                self.close(self.wait, c["pay"])
                got = True
            self.wait = c
        if got:
            self.parts = self.parts[-self.keep:]
            self.at = np.cumsum([0] + [len(p[0]) for p in self.parts])
            self.T = int(self.at[-1])
        return got

    def close(self, c, late):
        T, n = c["lid"].shape
        r = np.zeros((T, n), np.float32)
        for p in (c["pay"], late):
            if len(p):
                row, i = p[:, 0].astype(np.int64) - c["t0"], p[:, 1].astype(np.int64)
                ok = (row >= 0) & (row < T)
                np.add.at(r, (row[ok], i[ok]), p[ok, 2].astype(np.float32))
        x = torch.cat([torch.as_tensor(c["h"], device=self.dev), torch.as_tensor(np.stack([c["peak"], c["phis"]], -1), device=self.dev, dtype=torch.float16)], -1)
        live = torch.ones(T, n, device=self.dev)
        live[:-1] = torch.as_tensor(c["lid"][1:] == c["lid"][:-1], device=self.dev).float()
        if self.parts:
            self.parts[-1][2][-1] = torch.as_tensor(c["lid"][0] == self.parts[-1][3], device=self.dev).float()
        self.parts.append((x, torch.as_tensor(r, device=self.dev), live, c["lid"][-1].copy()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--init", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=100.0)
    ap.add_argument("--keep", type=int, default=36, help="recorded chunks of 1,000 ticks kept per process")
    ap.add_argument("--L", type=int, default=512)
    ap.add_argument("--B", type=int, default=48)
    ap.add_argument("--lam", type=float, default=0.998)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--pub", type=float, default=30.0)
    ap.add_argument("--rate", type=float, default=10.0, help="at most this many updates per second")
    ap.add_argument("--hold", type=int, default=8, help="every this-many-th body is never fit on; the explained variance of its returns is the check")
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev, rng, out = torch.device(a.device), np.random.default_rng(a.seed), Path(a.out)
    torch.manual_seed(a.seed)
    streams = [Stream(r, dev, a.keep) for r in a.runs]
    if a.init:
        net, meta = far.load(a.init, dev)
        net.train()
        steps = int(meta.get("steps", 0))
    else:
        net, steps = None, 0
    tgt, opt, t0, t_pub, done, log, acc = None, None, time.time(), time.time(), 0, out.parent / "far_train.jsonl", []
    while time.time() - t0 < a.minutes * 60 and not (out.parent / "STOP").exists():
        new = [s.poll() for s in streams]
        live = [s for s in streams if s.T > a.L + 1]
        if not live:
            time.sleep(2.0)
            continue
        if net is None:
            net = far.Far(live[0].parts[0][0].shape[-1] - 2, 2).to(dev)
            z = torch.cat([p[0].flatten(0, 1).float() for s in live for p in s.parts])
            net.mu.copy_(z.mean(0))
            net.sd.copy_(z.std(0).clamp(min=1e-3))
        if tgt is None:
            tgt = far.Far(**net.cfg()).to(dev)
            tgt.load_state_dict(net.state_dict())
            opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
        w = np.asarray([s.T for s in live], np.float64)

        def draw(B, held):
            xs, rs, ls = [], [], []
            for j in rng.choice(len(live), B, p=w / w.sum()):
                s = live[j]
                n = s.parts[0][0].shape[1]
                bs = [b for b in range(n) if (b % a.hold == a.hold - 1) == held]
                x, r, l = s.window(int(rng.integers(0, s.T - a.L)), a.L, int(rng.choice(bs)))
                xs.append(x)
                rs.append(r)
                ls.append(l)
            return torch.stack(xs, 1), torch.stack(rs, 1), torch.stack(ls, 1)

        xb, rb, lb = draw(a.B, False)
        with torch.no_grad():
            G = far.returns(rb, lb, tgt(xb), net.gammas, a.lam)
        loss = net.loss(xb[:-1], G[:-1]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0))
        opt.step()
        with torch.no_grad():
            for p, q in zip(net.parameters(), tgt.parameters()):
                q.lerp_(p, 0.01)
        steps, done = steps + 1, done + 1
        acc.append((float(loss.detach()), gn))
        if time.time() - t_pub >= a.pub:
            net.eval()
            with torch.no_grad():
                xh, rh, lh = draw(a.B, True)
                Gh = far.returns(rh, lh, tgt(xh), net.gammas, a.lam)[:-1]
                vh = net(xh[:-1])
                ev = [round(1.0 - float(((Gh[..., j] - vh[..., j]) ** 2).mean() / Gh[..., j].var().clamp(min=1e-12)), 4) for j in range(len(net.gammas))]
                act = net.body((xh[:-1].float() - net.mu) / net.sd).flatten(0, 1)
                layers = {n_: [round(float(p.grad.norm()), 5), round(float(p.norm()), 2)] for n_, p in net.named_parameters() if p.dim() > 1 and p.grad is not None}
                row = {"minutes": round((time.time() - t0) / 60, 2), "steps": steps, "updates": done, "loss": round(float(np.mean([x[0] for x in acc])), 5), "grad": round(float(np.mean([x[1] for x in acc])), 4),
                       "layers_grad_w": layers, "dead_last": round(float((act.abs().max(0).values < 1e-6).float().mean()), 4),
                       "ticks": int(w.sum()), "streams": len(live), "held_ev": ev, "held_v_sd": round(float(vh[..., -1].std()), 5), "held_G_sd": round(float(Gh[..., -1].std()), 5),
                       "pay_per_body_h": round(float(sum(float(p[1].sum()) for s in live for p in s.parts) / (sum(p[1].numel() for s in live for p in s.parts) / 36000)), 4)}
            net.train()
            far.save(net, out, steps=steps, extra="both", minutes=row["minutes"])
            with open(log, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
            t_pub, acc = time.time(), []
        lag = done / max(time.time() - t0, 1e-9) - a.rate
        if lag > 0:
            time.sleep(min(1.0, lag / a.rate))
    if net is not None:
        far.save(net, out, steps=steps, extra="both")


if __name__ == "__main__":
    main()
