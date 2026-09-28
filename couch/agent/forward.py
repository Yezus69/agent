import numpy as np
import torch
import torch.nn as nn

from couch.agent.hindsight import BLK, H, W, edges

K = 20
NB = 5


def pads(p):
    s = p[..., 0].astype(np.float32)
    return np.concatenate([np.stack([(s % 5 - 2) / 2, (s // 5 - 2) / 2], -1), p[..., 1:1 + NB].astype(np.float32)], -1)


def window(tok, u, v, r):
    g = np.pad(tok, ((r, r), (r, r), (0, 0)))
    rr, cc = int(np.clip(v // 16, 0, 14)), int(np.clip(u // 16, 0, 19))
    return g[rr:rr + 2 * r + 1, cc:cc + 2 * r + 1].reshape(-1)


def flow_at(back, p, avoid):
    rr, cc = np.mgrid[: H // BLK, : W // BLK]
    cy, cx = (rr + 0.5) * BLK, (cc + 0.5) * BLK
    m = (np.abs(cx - p[0]) <= 20) & (np.abs(cy - p[1]) <= 20)
    for f in avoid:
        if f is not None:
            m &= ~((np.abs(cx - f[0]) <= 18) & (cy >= f[1] - 44) & (cy <= f[1] + 8))
    if m.sum() < 3:
        m = (np.abs(cx - p[0]) <= 44) & (np.abs(cy - p[1]) <= 44)
    return np.median(back[m].astype(np.float64), 0) if m.any() else np.zeros(2)


def ahead(e, t, q, k, thr=0.5):
    out, p = [], np.asarray(q, np.float64)
    for j in range(t, t + k):
        avoid = [e["feet"][x, :2] if e["feet"][x, 2] >= thr else None for x in (j, j + 1)]
        n = p.copy()
        for _ in range(2):
            n = p - flow_at(e["back"][j], n, avoid)
        p = n
        out.append(p.copy())
    return np.array(out)


def context(e, t, thr=0.5):
    f = e["feet"][t, :2]
    tok = e["tok"][t].astype(np.float32)
    pooled = tok.reshape(3, 5, 4, 5, 32).mean((1, 3)).reshape(-1)
    disp = np.concatenate([(f - e["feet"][t - j, :2]) / 20 for j in (1, 2, 3)])
    ground = np.concatenate([flow_at(e["back"][t - j], f, [f]) / 20 for j in (1, 2, 3)])
    return np.concatenate([window(tok, f[0], f[1], 2), pooled, f / [W, H], [e["feet"][t, 2]], disp, ground, pads(e["pad"][t - 4:t]).reshape(-1)]).astype(np.float32)


def query(e, t, q):
    f = e["feet"][t, :2]
    return np.concatenate([window(e["tok"][t].astype(np.float32), q[0], q[1], 1), (q - f) / 100, q / [W, H]]).astype(np.float32)


def samples(e, rng, per=2, thr=0.5, dark=20.0, stride=1):
    n = len(e["pad"])
    seen = e["feet"][:, 2] >= thr
    ok = np.zeros(n, bool)
    ok[4:n - K - 1] = True
    ok &= seen & np.roll(seen, 1) & np.roll(seen, 2) & np.roll(seen, 3) & (e["dark"] >= dark)
    out = []
    for t in np.flatnonzero(ok)[::stride]:
        if not (e["dark"][t:t + K + 1] >= dark).all():
            continue
        f = e["feet"][t, :2]
        ctx = context(e, t)
        chunk = pads(e["pad"][t:t + K])
        for _ in range(per):
            q = f + np.array([rng.uniform(-110, 110), rng.uniform(-45, 25)])
            if not (8 <= q[0] < W - 8 and 48 <= q[1] < H - 8):
                continue
            tr = ahead(e, t, q, K)
            fk = e["feet"][t + 1:t + K + 1]
            y = tr - fk[:, :2]
            m = (fk[:, 2] >= thr) & (tr[:, 0] >= 0) & (tr[:, 0] < W) & (tr[:, 1] >= 0) & (tr[:, 1] < H)
            if np.isfinite(ctx).all() and np.isfinite(y[m]).all():
                out.append((ctx, query(e, t, q), chunk, np.nan_to_num(y).astype(np.float32), m, (q - f).astype(np.float32)))
    return out


class Forward(nn.Module):
    def __init__(self, dc, dq, da=2 + NB, h=512, g=256, drop=0.1):
        super().__init__()
        self.cfg = {"dc": dc, "dq": dq, "da": da, "h": h, "g": g, "drop": drop}
        self.register_buffer("mu", torch.zeros(dc + dq))
        self.register_buffer("sd", torch.ones(dc + dq))
        self.ctx = nn.Sequential(nn.Linear(dc + dq, h), nn.GELU(), nn.Dropout(drop), nn.Linear(h, h), nn.GELU())
        self.h0, self.inp = nn.Linear(h, g), nn.Linear(da, 64)
        self.gru = nn.GRU(64, g, batch_first=True)
        self.head = nn.Sequential(nn.Linear(g + h, h), nn.GELU(), nn.Linear(h, 2))

    def encode(self, c, q):
        return self.ctx((torch.cat([c, q], -1) - self.mu) / self.sd)

    def forward(self, c, q, a, q0):
        hc = self.encode(c, q)
        if hc.shape[0] != a.shape[0]:
            hc = hc.repeat_interleave(a.shape[0] // hc.shape[0], 0)
            q0 = q0.repeat_interleave(a.shape[0] // q0.shape[0], 0)
        y, _ = self.gru(self.inp(a), self.h0(hc)[None].contiguous())
        return q0[:, None] + self.head(torch.cat([y, hc[:, None].expand(-1, a.shape[1], -1)], -1)) * 10

    def save(self, path, **extra):
        torch.save({"cfg": self.cfg, "net": self.state_dict(), **extra}, path)

    @classmethod
    def load(cls, path, device="cuda"):
        c = torch.load(path, map_location="cpu", weights_only=False)
        m = cls(**c["cfg"])
        m.load_state_dict(c["net"])
        return m.to(device).eval()


def programs(nb=NB, a_idx=0, z_idx=2):
    cells = [c for c in range(25) if max(abs(c % 5 - 2), abs(c // 5 - 2)) == 2] + [12]
    out, kinds = [], []
    for c in cells:
        for kind in ("go", "jump", "pound"):
            p = np.zeros((K, 1 + nb), np.int64)
            p[:, 0] = c
            if kind != "go":
                p[0:3, 1 + a_idx] = 1
            if kind == "pound":
                p[6, 1 + z_idx] = 1
            out.append(p)
            kinds.append(kind)
    return np.stack(out), np.array(kinds)
