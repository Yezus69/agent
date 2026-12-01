import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.adapter.base import CELLS, stick_dir
from couch.brain.perception import CrossAttn, RMSNorm, Tokenizer, grid_pos, sincos

LOSSES = ("wm_layout", "wm_motion", "cf_layout", "cf_motion", "cons_phi", "cons_h", "place")
TINY = 1e-12
STICK = torch.tensor([[ux * r / 2, uy * r / 2, r / 2] for ux, uy, r in map(stick_dir, range(CELLS))])


def _cell_map(f):
    xy = STICK[:, :2].double()
    d = torch.cdist(torch.stack(f(xy[:, 0], xy[:, 1]), 1), xy)
    assert float(d.min(1).values.max()) < 1e-6
    return d.argmin(1)


ROT90 = _cell_map(lambda x, y: (-y, x))
ROT180 = _cell_map(lambda x, y: (-x, -y))
MIRROR = _cell_map(lambda x, y: (-x, y))


def encode_pad(pad, n_buttons=9, xf=None):
    pad = torch.as_tensor(pad)
    nb = pad.shape[-1] - 1
    assert nb <= n_buttons
    s = STICK.to(pad.device)[pad[..., 0].long()]
    b = torch.cat([(pad[..., 1:] > 0).float(), s.new_zeros(*pad.shape[:-1], n_buttons - nb)], -1)
    if xf is not None:
        rot, perm = xf
        lead = (pad.shape[0],) + (1,) * (pad.dim() - 2)
        s = torch.cat([(rot.to(s).view(*lead, 2, 2) @ s[..., :2, None]).squeeze(-1), s[..., 2:]], -1)
        b = b.gather(-1, perm.to(pad.device).view(*lead, n_buttons).expand(b.shape))
    return torch.cat([s, b], -1)


def random_xf(n, n_buttons=9, mirror=True, generator=None):
    a = torch.rand(n, generator=generator, dtype=torch.float64) * 2 * math.pi
    rot = torch.stack([torch.stack([a.cos(), -a.sin()], -1), torch.stack([a.sin(), a.cos()], -1)], -2)
    if mirror:
        rot[:, :, 0] *= 1 - 2 * (torch.rand(n, generator=generator) < 0.5).double()[:, None]
    return rot.float(), torch.rand(n, n_buttons, generator=generator).argsort(-1)


def identity_xf(n, n_buttons=9):
    return torch.eye(2).expand(n, 2, 2).clone(), torch.arange(n_buttons).expand(n, n_buttons).clone()


def rope(pos, dh):
    a = pos.double()[..., None] * 10000.0 ** (-torch.arange(0, dh, 2, dtype=torch.float64, device=pos.device) / dh)
    return a.cos().float(), a.sin().float()


def rotate(x, cs):
    c, s = cs
    x1, x2 = x.float().chunk(2, -1)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], -1).to(x.dtype)


def cos(a, b):
    return (a * b).sum(-1) / ((a * a).sum(-1) * (b * b).sum(-1) + TINY).sqrt()


def score(pred, y0, y):
    dp, dy = (pred - y0).flatten(-2), (y - y0).flatten(-2)
    return 0.5 * cos(dp, dy) + 0.5 * cos(pred.flatten(-2), y.flatten(-2))


class Block(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.qn, self.kn = RMSNorm(self.dh), RMSNorm(self.dh)
        self.drop = nn.Dropout(dropout)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d))

    def _qkv(self, x, cs):
        B, N, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, N, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        q, k = self.qn(q), self.kn(k)
        if cs is not None:
            q, k = rotate(q, cs), rotate(k, cs)
        return q, k, v

    def _out(self, x, a):
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(x.shape)))
        return x + self.drop(self.mlp(self.n2(x)))

    def forward(self, x, mask=None, cs=None):
        q, k, v = self._qkv(x, cs)
        return self._out(x, F.scaled_dot_product_attention(q, k, v, attn_mask=mask))

    def step(self, x, ck, cv, s0, mask, cs):
        q, k, v = self._qkv(x, cs)
        ck[:, :, s0:s0 + x.shape[1]] = k
        cv[:, :, s0:s0 + x.shape[1]] = v
        return self._out(x, F.scaled_dot_product_attention(q, ck.to(q.dtype), cv.to(q.dtype), attn_mask=mask))


class MemAttn(nn.Module):
    def __init__(self, d, heads, dropout, d_mem):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.nq, self.nk = RMSNorm(d), RMSNorm(d_mem)
        self.q, self.kv, self.proj = nn.Linear(d, d), nn.Linear(d_mem, 2 * d), nn.Linear(d, d)
        self.qn, self.kn = RMSNorm(self.dh), RMSNorm(self.dh)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, m, valid):
        B, N, D = x.shape
        q = self.qn(self.q(self.nq(x)).view(B, N, self.h, self.dh).transpose(1, 2))
        k, v = self.kv(self.nk(m.to(x.dtype))).view(m.shape[0], m.shape[1], 2, self.h, self.dh).permute(2, 0, 3, 1, 4)
        k, mask = self.kn(k), valid[:, None, None]
        if m.shape[0] != B:
            k, v, mask = k.expand(B, -1, -1, -1), v.expand(B, -1, -1, -1), mask.expand(B, -1, -1, -1)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return x + self.drop(self.proj(a.transpose(1, 2).reshape(B, N, D)))


class Place(nn.Module):
    def __init__(self, d_in=256, d=256, layers=2, heads=4, queries=4, z_dim=128, dropout=0.1, patch_drop=0.5):
        super().__init__()
        self.register_buffer("pos", grid_pos(8, d), persistent=False)
        self.inp = nn.Linear(d_in, d)
        self.blocks = nn.ModuleList(Block(d, heads, dropout) for _ in range(layers))
        self.q = nn.Parameter(torch.randn(queries, d) * 0.02)
        self.pool = CrossAttn(d, heads, dropout)
        self.out = nn.Linear(queries * d, z_dim)
        self.patch_drop = patch_drop

    def forward(self, Xs, drop=False):
        lead = Xs.shape[:-2]
        x = self.inp(Xs.reshape(-1, *Xs.shape[-2:]).to(self.inp.weight.dtype)) + self.pos
        if drop and self.patch_drop > 0:
            keep = max(1, round(x.shape[1] * (1 - self.patch_drop)))
            idx = torch.rand(x.shape[:2], device=x.device).argsort(1)[:, :keep]
            x = x.gather(1, idx[..., None].expand(-1, -1, x.shape[-1]))
        for blk in self.blocks:
            x = blk(x)
        z = self.out(self.pool(self.q.expand(x.shape[0], -1, -1), x).flatten(1))
        return z.view(*lead, -1)


class Stream:
    def __init__(self, n, L, layers, heads, dh, tok, device, dtype, mem_d=0):
        self.L, self.tok, self.ptr = L, tok, 0
        self.k = torch.zeros(layers, n, heads, L * tok, dh, device=device, dtype=dtype)
        self.v = torch.zeros_like(self.k)
        self.valid = torch.zeros(n, L, dtype=torch.bool, device=device)
        self.pos = torch.zeros(n, dtype=torch.long, device=device)
        self.mem = torch.zeros(n, L, mem_d, device=device, dtype=dtype) if mem_d else None


class Brain(nn.Module):
    def __init__(self, d=384, layers=4, heads=6, w_layers=4, f_dim=256, f_layers=2, f_heads=4, f_queries=4, z_dim=128,
                 tok_dim=256, slots=16, n_buttons=9, L=64, H=8, dropout=0.1, patch_drop=0.5, wm_positions=8,
                 n_alt_other=4, cal_size=8192, norm_window=100, w_mem=False, cons=True):
        cfg = {k: v for k, v in locals().items() if k not in ("self", "__class__")}
        super().__init__()
        self.cfg = cfg
        self.d, self.heads, self.nb, self.L, self.H, self.ns, self.c = d, heads, n_buttons, L, H, slots, tok_dim
        self.tok = Tokenizer(tok_dim, d, slots, heads, dropout)
        self.pad_enc = nn.Sequential(nn.Linear(3 + n_buttons, d), nn.SiLU(), nn.Linear(d, d))
        self.emb = nn.Parameter(torch.randn(slots + 2, d) * 0.02)
        self.blocks = nn.ModuleList(Block(d, heads, dropout) for _ in range(layers))
        self.norm = RMSNorm(d)
        self.w_emb = nn.Parameter(torch.randn(slots + 1, d) * 0.02)
        self.w_act = nn.Parameter(torch.randn(d) * 0.02)
        self.w_blocks = nn.ModuleList(Block(d, heads, dropout) for _ in range(w_layers))
        self.w_mem = nn.ModuleList(MemAttn(d, heads, dropout, 2 * d) for _ in range(w_layers)) if w_mem else None
        self.w_norm = RMSNorm(d)
        self.y_head = nn.Linear(d, 16 * 2 * tok_dim)
        self.phi_head = nn.Linear(d, z_dim)
        self.h_head = nn.Linear(d, d)
        self.place = Place(tok_dim, f_dim, f_layers, f_heads, f_queries, z_dim, dropout, patch_drop)
        self.cf_scale = nn.Parameter(torch.full((2,), math.log(10.0)))
        self.place_scale = nn.Parameter(torch.zeros(()))
        self.register_buffer("lmean", torch.zeros(len(LOSSES)))
        self.register_buffer("lcount", torch.zeros(len(LOSSES)))
        self.register_buffer("cal_d", torch.zeros(cal_size))
        self.register_buffer("cal_t", torch.zeros(cal_size))
        self.register_buffer("cal_n", torch.zeros((), dtype=torch.long))
        self.register_buffer("cal_ptr", torch.zeros((), dtype=torch.long))

    def _tick_tokens(self, X, D, prev, xf=None):
        s = self.tok(X, D)
        p = self.pad_enc(encode_pad(prev, self.nb, xf).to(s.device))
        return torch.cat([s, p.unsqueeze(-2), torch.zeros_like(p).unsqueeze(-2)], -2) + self.emb

    def forward(self, X, D, prev, stream=None, xf=None, mem=False):
        B, T = X.shape[:2]
        n = self.ns + 2
        x = self._tick_tokens(X, D, prev, xf).flatten(1, 2)
        tick = torch.arange(T, device=x.device).repeat_interleave(n)
        seg = (torch.zeros(B, T, dtype=torch.long, device=x.device) if stream is None else stream).repeat_interleave(n, 1)
        dt = tick[:, None] - tick[None]
        mask = ((dt >= 0) & (dt < self.L))[None] & (seg[:, :, None] == seg[:, None])
        cs = tuple(a[None, None] for a in rope(tick, self.d // self.heads))
        for blk in self.blocks:
            x = blk(x, mask[:, None], cs)
        x = self.norm(x).view(B, T, n, -1)
        return (x[:, :, -1], x[:, :, :self.ns], self._mem_tok(x)) if mem else (x[:, :, -1], x[:, :, :self.ns])

    def new_stream(self, n=1, device=None, dtype=None):
        p = next(self.parameters())
        return Stream(n, self.L, len(self.blocks), self.heads, self.d // self.heads, self.ns + 2, device or p.device,
                      dtype or p.dtype, 2 * self.d if self.w_mem is not None else 0)

    def step(self, st, X, D, prev, new=None, xf=None):
        if new is not None:
            m = torch.as_tensor(new, device=st.valid.device).bool()
            st.valid[m] = False
            st.pos[m] = 0
        x = self._tick_tokens(X, D, prev, xf)
        st.valid[:, st.ptr] = True
        mask = st.valid.repeat_interleave(st.tok, 1)[:, None, None]
        cs = tuple(a[:, None, None] for a in rope(st.pos, self.d // self.heads))
        for i, blk in enumerate(self.blocks):
            x = blk.step(x, st.k[i], st.v[i], st.ptr * st.tok, mask, cs)
        x = self.norm(x)
        if st.mem is not None:
            st.mem[:, st.ptr] = self._mem_tok(x).to(st.mem.dtype)
        st.ptr = (st.ptr + 1) % st.L
        st.pos += 1
        return x[:, -1], x[:, :self.ns]

    def _mem_tok(self, x):
        return torch.cat([x[..., self.ns, :], x[..., :self.ns, :].mean(-2)], -1)

    def memory(self, st):
        return st.mem, st.valid.clone()

    def window(self, m, stream, b, t):
        j = t[:, None] + torch.arange(1 - self.L, 1, device=t.device)
        jc = j.clamp(min=0)
        return m[b[:, None], jc], (j >= 0) & (stream[b[:, None], jc] == stream[b, t][:, None])

    def targets(self, X, D):
        s = X.shape
        return X.reshape(*s[:-2], 4, 2, 4, 2, s[-1]).mean((-4, -2)).flatten(-3, -2), D

    def predict(self, h, slots, pads, y0, xf=None, mem=None):
        N, K = pads.shape[:2]
        nc = self.ns + 1
        a = self.pad_enc(encode_pad(pads, self.nb, xf).to(h.device)) + sincos(torch.arange(1, K + 1, device=h.device), self.d) + self.w_act
        x = torch.cat([torch.cat([h[:, None], slots], 1) + self.w_emb, a], 1)
        i = torch.arange(nc + K, device=h.device)
        mask = (i[None] < nc) | ((i[:, None] >= nc) & (i[None] <= i[:, None]))
        assert (mem is not None) == (self.w_mem is not None), "pass mem exactly when the Brain has w_mem"
        for j, blk in enumerate(self.w_blocks):
            if mem is not None:
                x = self.w_mem[j](x, *mem)
            x = blk(x, mask)
        x = self.w_norm(x)
        y = self.y_head(x[:, nc:]).view(N, K, 16, 2, self.c)
        last = x[:, -1]
        return {"layout": y0[0][:, None] + y[..., 0, :], "motion": y0[1][:, None] + y[..., 1, :],
                "phi": self.phi_head(last), "h": self.h_head(last)}

    def dist(self, za, zb):
        k = za.shape[-1] // 2
        ds = ((za[..., :k] - zb[..., :k]).pow(2).sum(-1) + TINY).sqrt() - TINY ** 0.5
        return ds + (za[..., k:] - zb[..., k:]).relu().amax(-1)

    def ticks(self, d):
        n = int(self.cal_n)
        if n == 0:
            return torch.full_like(d, float("nan"))
        sd, st = self.cal_d[:n].sort().values, self.cal_t[:n].sort().values
        if n == 1:
            return torch.full_like(d, float(st[0]))
        x = d.float().contiguous()
        j = torch.searchsorted(sd, x).clamp(1, n - 1)
        w = ((x - sd[j - 1]) / (sd[j] - sd[j - 1]).clamp_min(TINY)).clamp(0, 1)
        return st[j - 1] + w * (st[j] - st[j - 1])

    @torch.no_grad()
    def _calibrate(self, d, dt):
        S = self.cal_d.shape[0]
        d, dt = d[-S:].float(), dt[-S:].float()
        idx = (self.cal_ptr + torch.arange(d.shape[0], device=d.device)) % S
        self.cal_d[idx], self.cal_t[idx] = d, dt
        self.cal_ptr.copy_((self.cal_ptr + d.shape[0]) % S)
        self.cal_n.copy_((self.cal_n + d.shape[0]).clamp(max=S))

    def _clean_place(self, Xs):
        was = self.place.training
        self.place.eval()
        try:
            with torch.no_grad():
                return self.place(Xs)
        finally:
            self.place.train(was)

    def alternatives(self, ex, b, t, pad, stream):
        n, H = ex.shape[:2]
        S = pad.shape[1] - H
        s = ex[..., 0].long()
        out = []
        for tab in (ROT90, ROT180, MIRROR):
            a = ex.clone()
            a[..., 0] = tab.to(s.device)[s].to(ex.dtype)
            out.append(a)
        src = torch.ones(n, len(out), dtype=torch.bool, device=ex.device)
        m = self.cfg["n_alt_other"]
        alts = torch.stack(out, 1)
        if m:
            inside = (stream[:, :S] == stream[:, H - 1:S + H - 1]).flatten()
            same = (stream[b, t][:, None] == stream[:, :S].flatten()[None]) & inside[None]
            same[torch.arange(n, device=ex.device), b * S + t] = False
            has = same.any(1)
            pick = torch.multinomial(same.float() + (~has[:, None]).float(), m, replacement=True)
            oth = pad[(pick // S)[..., None], (pick % S)[..., None] + torch.arange(H, device=ex.device)]
            alts = torch.cat([alts, oth], 1)
            src = torch.cat([src, has[:, None].expand(n, m)], 1)
        ident = (encode_pad(alts, self.nb) == encode_pad(ex, self.nb)[:, None]).all(-1).long().cumprod(2).bool()
        return alts, src[:, :, None] & ~ident

    def param_groups(self, weight_decay):
        dec = [p for k, p in self.named_parameters() if k.endswith(".weight") and p.ndim >= 2]
        ids = {id(p) for p in dec}
        return [{"params": dec, "weight_decay": weight_decay},
                {"params": [p for p in self.parameters() if id(p) not in ids], "weight_decay": 0.0}]

    def losses(self, batch, update=None):
        upd = self.training if update is None else bool(update)
        X, D, Xs, pad, prev, stream = (batch[k] for k in ("X", "D", "Xs", "pad", "prev", "stream"))
        B, T = X.shape[:2]
        H, dev = self.H, X.device
        fresh = batch.get("fresh", torch.zeros(B, T, dtype=torch.bool, device=dev))
        still = batch.get("still", torch.ones(B, T, dtype=torch.bool, device=dev))
        xf = (batch["xf_rot"], batch["xf_perm"]) if "xf_rot" in batch else None
        terms, parts = {}, {}
        out = self(X, D, prev, stream, xf, mem=self.w_mem is not None)
        h, slots = out[0], out[1]
        yl, ym = self.targets(X.float(), D.float())
        S = T - H
        if "t" in batch:
            P = batch["t"].shape[1]
            t = batch["t"].to(dev).flatten()
        else:
            P = min(self.cfg["wm_positions"], S)
            t = torch.rand(B, S, device=dev).argsort(1)[:, :P].flatten()
        b = torch.arange(B, device=dev).repeat_interleave(P)
        n = b.shape[0]
        tk = t[:, None] + torch.arange(H + 1, device=dev)
        ok = (stream[b[:, None], tk[:, 1:]] == stream[b, t][:, None]).long().cumprod(1).bool()
        ex = pad[b[:, None], tk[:, :-1]]
        y0 = (yl[b, t], ym[b, t])
        tgt = (yl[b[:, None], tk[:, 1:]], ym[b[:, None], tk[:, 1:]])
        xr = None if xf is None else (xf[0][b], xf[1][b])
        mem = None if self.w_mem is None else self.window(out[2], stream, b, t)
        pr = self.predict(h[b, t], slots[b, t], ex, y0, xr, mem)
        alts, valid = self.alternatives(ex, b, t, pad, stream)
        A = alts.shape[1]
        with torch.no_grad():
            rep = lambda z: z.repeat_interleave(A + 1, 0)
            pa = self.predict(rep(h[b, t]), rep(slots[b, t]), torch.cat([ex[:, None], alts], 1).flatten(0, 1),
                              (rep(y0[0]), rep(y0[1])), None if xr is None else tuple(map(rep, xr)),
                              None if mem is None else tuple(map(rep, mem)))
        rows = ok & valid.any(1)
        rH, fH = rows[:, -1], rows[:, -1] & fresh[b, t]
        okH = ok[:, -1]
        w = ok.float()
        scale = self.cf_scale.exp().clamp(max=100.0)
        for j, part in enumerate(("layout", "motion")):
            y_0, y = y0[j].float(), tgt[j].float()
            p = pr[part].float()
            if ok.any():
                terms[f"wm_{part}"] = ((p - y).abs().mean((-2, -1)) * w).sum() / w.sum()
            if okH.any():
                parts[f"wm_l1_{part}_H"] = (p[:, -1] - y[:, -1]).abs()[okH].mean().detach()
                parts[f"copy_l1_{part}_H"] = (y_0 - y[:, -1]).abs()[okH].mean()
            sc = score(pa[part].float().view(n, A + 1, H, 16, -1), y_0[:, None, None], y[:, None])
            alt = sc[:, 1:].masked_fill(~valid, float("-inf"))
            lg = torch.cat([score(p, y_0[:, None], y)[:, None], sc[:, 1:]], 1) * scale[j]
            lg = torch.cat([lg[:, :1], lg[:, 1:].masked_fill(~valid, float("-inf"))], 1)
            if rows.any():
                terms[f"cf_{part}"] = (torch.logsumexp(lg, 1) - lg[:, 0])[rows].mean()
            win = sc[:, 0] > alt.amax(1)
            parts[f"cf_acc_{part}_H"] = win[:, -1][rH].float().mean()
            parts[f"cf_acc_{part}_mean"] = win[rows].float().mean()
            parts[f"cf_acc_{part}_H_fresh"] = win[:, -1][fH].float().mean()
        parts["cf_rows_H"], parts["cf_rows_H_fresh"] = rH.sum(), fH.sum()
        parts["cf_chance_H"] = (1.0 / (1 + valid[:, :, -1].sum(1).float()))[rH].mean()
        cH = okH & still[b, t + H] & bool(self.cfg["cons"])
        if cH.any():
            rel = lambda p, y: ((p.float() - y).pow(2).sum(-1) / (y.pow(2).sum(-1) + TINY)).mean()
            zH = self._clean_place(Xs[b, t + H][cH]).float()
            hH = h[b, t + H][cH].detach().float()
            terms["cons_phi"] = rel(pr["phi"][cH], zH)
            terms["cons_h"] = rel(pr["h"][cH], hH)
            parts["copy_cons_phi"] = rel(self._clean_place(Xs[b, t][cH]), zH)
            parts["copy_cons_h"] = rel(h[b, t][cH].detach(), hH)
        parts["cons_rows"] = cH.sum()
        if "pa" in batch:
            self._place_loss(batch, upd, terms, parts)
        total = torch.zeros((), device=dev)
        for j, name in enumerate(LOSSES):
            v = terms.get(name)
            if v is None:
                continue
            parts[name] = v.detach()
            if upd:
                self.lcount[j] += 1
                self.lmean[j] += (v.detach().float() - self.lmean[j]) / self.lcount[j].clamp(max=self.cfg["norm_window"])
            m = torch.where(self.lcount[j] > 0, self.lmean[j], v.detach().float())
            total = total + v.float() / m.clamp_min(TINY)
        return total, parts

    def _place_loss(self, batch, upd, terms, parts):
        pa, pp, pdt, ps = batch["pa"], batch["pp"], batch["pdt"], batch["pstream"]
        N = pa.shape[0]
        i = torch.arange(N, device=pa.device)
        eye = i[:, None] == i[None]
        za, zp = self.place(pa, drop=self.training), self.place(pp, drop=self.training)
        dm = self.dist(za[:, None].float(), zp[None].float())
        cand = ps[:, None] == ps[None]
        if "pa_id" in batch:
            a_id, p_id = batch["pa_id"], batch["pp_id"]
            cand &= eye | ~((p_id[None] == p_id[:, None]) | (p_id[None] == a_id[:, None]))
        lg = (-self.place_scale.exp().clamp(max=100.0) * dm).masked_fill(~cand, float("-inf"))
        r, c = cand.sum(1) > 1, cand.sum(0) > 1
        if r.any():
            terms["place"] = 0.5 * (F.cross_entropy(lg[r], i[r]) + F.cross_entropy(lg.T[c], i[c]))
        win = dm.diagonal() < dm.detach().masked_fill(~cand | eye, float("inf")).amin(1)
        parts["place_acc"] = win[r].float().mean()
        parts["place_chance"] = (1.0 / cand.sum(1)[r].float()).mean()
        parts["place_rows"] = r.sum()
        if upd:
            sel = pdt <= 2 * self.L
            if bool(sel.any()):
                self._calibrate(self.dist(self._clean_place(pa[sel]), self._clean_place(pp[sel])), pdt[sel])
        parts["cal_n"] = self.cal_n.clone()
