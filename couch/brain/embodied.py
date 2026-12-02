import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.brain.core import Block, STICK, encode_pad, rope
from couch.brain.perception import RMSNorm

N_STICK = 25
N_SENSE = 6


def make_grid_coords(g=8):
    c = torch.linspace(-1.0, 1.0, g)
    yy, xx = torch.meshgrid(c, c, indexing="ij")
    return torch.stack([xx.flatten(), yy.flatten()], -1)  # (64, 2)


def goal_correspondence(V, G, has_goal, coords, temp=15.0):
    # V, G: (..., 64, D) unit vectors; has_goal: (...,) float in {0, 1}
    orig = V.shape[:-2]
    N = math.prod(orig)
    v = V.reshape(N, 64, -1).float()
    g = G.reshape(N, 64, -1).float()
    hg = has_goal.reshape(N, 1, 1).float()
    C = torch.bmm(v, g.transpose(1, 2))  # (N, 64, 64)
    w = F.softmax(C * temp, dim=-1)
    shift = (w @ coords.to(v.device, v.dtype)) - coords.to(v.device, v.dtype)[None]  # (N, 64, 2)
    max_s = C.amax(dim=-1, keepdim=True)
    self_s = C.diagonal(dim1=1, dim2=2)[..., None]
    out = torch.cat([shift, max_s, self_s], -1) * hg  # (N, 64, 4)
    return out.view(*orig, 64, 4)


class SpatialStem(nn.Module):
    def __init__(self, d_vis=128, d_out=384, d_mid=160):
        super().__init__()
        self.register_buffer("coords", make_grid_coords(8), persistent=False)
        # Per-patch inputs: S (d_vis), M (d_vis), G_masked (d_vis), corr (4), xy (2)
        c_in = 3 * d_vis + 6
        self.in_proj = nn.Conv2d(c_in, d_mid, kernel_size=1)
        self.res1 = nn.Sequential(nn.GroupNorm(8, d_mid), nn.SiLU(), nn.Conv2d(d_mid, d_mid, 3, padding=1),
                                  nn.GroupNorm(8, d_mid), nn.SiLU(), nn.Conv2d(d_mid, d_mid, 3, padding=1))
        self.down = nn.Sequential(nn.GroupNorm(8, d_mid), nn.SiLU(), nn.Conv2d(d_mid, 64, 3, stride=2, padding=1),
                                  nn.GroupNorm(8, 64), nn.SiLU())
        self.fc = nn.Linear(64 * 16, d_out)

    def forward(self, S, M, V, G_s, G_v, has_goal):
        lead = S.shape[:-2]
        N = math.prod(lead)
        dt = self.in_proj.weight.dtype
        corr = goal_correspondence(V, G_v, has_goal, self.coords).to(dt)
        hg = has_goal.reshape(N, 1, 1).to(dt)
        xy = self.coords.to(S.device, dt)[None].expand(N, -1, -1)
        x = torch.cat([S.reshape(N, 64, -1).to(dt), M.reshape(N, 64, -1).to(dt),
                       G_s.reshape(N, 64, -1).to(dt) * hg, corr.reshape(N, 64, 4), xy], -1)
        x = x.view(N, 8, 8, -1).permute(0, 3, 1, 2).contiguous()
        x = self.in_proj(x)
        x = x + self.res1(x)
        x = self.down(x).flatten(1)
        return self.fc(x).view(*lead, -1)


class CortexStream:
    def __init__(self, n, L, layers, heads, dh, device, dtype):
        self.L, self.ptr = L, 0
        self.k = torch.zeros(layers, n, heads, L, dh, device=device, dtype=dtype)
        self.v = torch.zeros_like(self.k)
        self.valid = torch.zeros(n, L, dtype=torch.bool, device=device)
        self.pos = torch.zeros(n, dtype=torch.long, device=device)


class EmbodiedBrain(nn.Module):
    def __init__(self, d_vis=128, d=384, layers=4, heads=6, L=128, n_buttons=9, n_stick=N_STICK, dropout=0.0):
        cfg = {k: v for k, v in locals().items() if k not in ("self", "__class__")}
        super().__init__()
        self.cfg = cfg
        self.d, self.n_heads, self.L, self.nb, self.n_stick = d, heads, L, n_buttons, n_stick
        self.stem = SpatialStem(d_vis=d_vis, d_out=d)
        self.pad_enc = nn.Sequential(nn.Linear(3 + n_buttons, d), nn.SiLU(), nn.Linear(d, d))
        self.sense_enc = nn.Sequential(nn.Linear(N_SENSE, d // 2), nn.SiLU(), nn.Linear(d // 2, d))
        self.in_norm = RMSNorm(d)
        self.blocks = nn.ModuleList(Block(d, heads, dropout) for _ in range(layers))
        self.norm = RMSNorm(d)
        # Policy heads: factorized stick (25) + independent buttons (9)
        self.pi_stick = nn.Linear(d, n_stick)
        self.pi_btn = nn.Linear(d, n_buttons)
        nn.init.normal_(self.pi_stick.weight, std=0.01)
        nn.init.zeros_(self.pi_stick.bias)
        nn.init.normal_(self.pi_btn.weight, std=0.01)
        nn.init.constant_(self.pi_btn.bias, -2.0)  # start calm on buttons (~12% press prob)
        # Twin mode value heads: explore (has_goal=0) vs goal-homing (has_goal=1)
        self.v_exp = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))
        self.v_goal = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))
        # Self-supervised sensorimotor auxiliary heads (in-context system ID)
        self.inv_head = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, n_stick + n_buttons))
        self.fwd_head = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, 17))  # 16 (4x4 motion mag) + 1 (d_step)

    def _tick_emb(self, S, M, V, G_s, G_v, has_goal, prev_pad, sense):
        vis = self.stem(S, M, V, G_s, G_v, has_goal)
        pe = self.pad_enc(encode_pad(prev_pad, self.nb).to(vis.device, vis.dtype))
        se = self.sense_enc(sense.to(vis.device, vis.dtype))
        return self.in_norm(vis + pe + se), vis

    def heads(self, h, has_goal):
        sl = self.pi_stick(h).float()
        bl = self.pi_btn(h).float()
        ve = self.v_exp(h).squeeze(-1).float()
        vg = self.v_goal(h).squeeze(-1).float()
        hg = has_goal.float()
        val = (1.0 - hg) * ve + hg * vg
        return sl, bl, val

    def forward_seq(self, S, M, V, G_s, G_v, has_goal, prev_pad, sense, seg):
        B, T = S.shape[:2]
        x, vis = self._tick_emb(S, M, V, G_s, G_v, has_goal, prev_pad, sense)
        tick = torch.arange(T, device=x.device)
        dt = tick[:, None] - tick[None]
        mask = ((dt >= 0) & (dt < self.L))[None] & (seg[:, :, None] == seg[:, None])
        cs = tuple(a[None, None] for a in rope(tick, self.d // self.n_heads))
        for blk in self.blocks:
            x = blk(x, mask[:, None], cs)
        h = self.norm(x)
        sl, bl, val = self.heads(h, has_goal)
        return h, vis, sl, bl, val

    forward = forward_seq

    def new_stream(self, n=1, device=None, dtype=None):
        p = next(self.parameters())
        return CortexStream(n, self.L, len(self.blocks), self.n_heads, self.d // self.n_heads,
                            device or p.device, dtype or p.dtype)

    def step(self, st, S, M, V, G_s, G_v, has_goal, prev_pad, sense, new=None):
        if new is not None:
            m = torch.as_tensor(new, device=st.valid.device).bool()
            st.valid[m] = False
            st.pos[m] = 0
        x, _ = self._tick_emb(S, M, V, G_s, G_v, has_goal, prev_pad, sense)
        x = x.unsqueeze(1)  # (B, 1, d)
        st.valid[:, st.ptr] = True
        mask = st.valid[:, None, None]  # (B, 1, 1, L)
        cs = tuple(a[:, None, None] for a in rope(st.pos, self.d // self.n_heads))
        for i, blk in enumerate(self.blocks):
            x = blk.step(x, st.k[i], st.v[i], st.ptr, mask, cs)
        h = self.norm(x.squeeze(1))
        st.ptr = (st.ptr + 1) % st.L
        st.pos += 1
        sl, bl, val = self.heads(h, has_goal)
        return h, sl, bl, val

    def aux_losses(self, h, vis, pad, M, d_step, seg):
        # Strictly same-episode consecutive ticks (t -> t+1)
        ok = seg[:, :-1] == seg[:, 1:]
        if not bool(ok.any()):
            z = h.new_zeros(())
            return z, z, z
        ht = h[:, :-1][ok]
        vn = vis[:, 1:][ok]
        pt = pad[:, :-1][ok]
        # 1. Inverse dynamics: (h_t, vis_{t+1}) -> pad_t
        inv = self.inv_head(torch.cat([ht, vn], -1)).float()
        l_inv_s = F.cross_entropy(inv[:, :self.n_stick], pt[:, 0].long().clamp(max=self.n_stick - 1))
        l_inv_b = F.binary_cross_entropy_with_logits(inv[:, self.n_stick:], (pt[:, 1:1 + self.nb] > 0).float())
        l_inv = l_inv_s + 0.5 * l_inv_b
        # 2. Forward visual-motion effect: (h_t, pad_t) -> (4x4 motion norm, d_step_{t+1})
        pe = self.pad_enc(encode_pad(pt, self.nb).to(ht.device, ht.dtype))
        fwd = self.fwd_head(torch.cat([ht, pe], -1)).float()
        mn = M[:, 1:][ok].float().norm(dim=-1).view(-1, 8, 8)
        m4 = F.avg_pool2d(mn[:, None], 2).flatten(1)  # (K, 16)
        ds = d_step[:, 1:][ok].float().unsqueeze(-1)
        tgt = torch.cat([m4, ds], -1)
        l_fwd = F.smooth_l1_loss(fwd, tgt)
        inv_acc = (inv[:, :self.n_stick].argmax(-1) == pt[:, 0].long().clamp(max=self.n_stick - 1)).float().mean()
        return l_inv, l_fwd, inv_acc

    def sample_pad(self, sl, bl, allowed=None, deterministic=False):
        if deterministic:
            stick = sl.argmax(-1)
            btn = (bl > 0).long()
        else:
            stick = torch.distributions.Categorical(logits=sl).sample()
            btn = torch.distributions.Bernoulli(logits=bl).sample().long()
        if allowed is not None:
            m = torch.as_tensor(allowed, device=btn.device, dtype=torch.bool)
            btn = btn * m[:btn.shape[-1]].long()
        logp = F.log_softmax(sl, -1).gather(-1, stick[..., None]).squeeze(-1)
        lp_b = -F.binary_cross_entropy_with_logits(bl, btn.float(), reduction="none")
        if allowed is not None:
            m = torch.as_tensor(allowed, device=btn.device, dtype=torch.float32)
            lp_b = lp_b * m[:btn.shape[-1]]
        logp = logp + lp_b.sum(-1)
        pad = torch.cat([stick[..., None], btn], -1)
        return pad, logp

    def eval_pad(self, sl, bl, pad, allowed=None):
        stick = pad[..., 0].long().clamp(max=self.n_stick - 1)
        btn = (pad[..., 1:1 + self.nb] > 0).float()
        lsm = F.log_softmax(sl, -1)
        logp_s = lsm.gather(-1, stick[..., None]).squeeze(-1)
        ent_s = -(lsm.exp() * lsm).sum(-1)
        lp_b = -F.binary_cross_entropy_with_logits(bl, btn, reduction="none")
        pb = torch.sigmoid(bl).clamp(1e-6, 1 - 1e-6)
        ent_b = -(pb * pb.log() + (1 - pb) * (1 - pb).log())
        if allowed is not None:
            m = torch.as_tensor(allowed, device=bl.device, dtype=torch.float32)
            lp_b = lp_b * m[:bl.shape[-1]]
            ent_b = ent_b * m[:bl.shape[-1]]
        return logp_s + lp_b.sum(-1), ent_s, ent_b.sum(-1)

    def hindsight_inputs(self, S, M, V, pad, prev_pad, sense, seg, d_step):
        B, T = S.shape[:2]
        dev = S.device
        k = torch.randint(4, 25, (B, T), device=dev)
        t_idx = torch.arange(T, device=dev)[None].expand(B, T)
        t_fut = (t_idx + k).clamp(max=T - 1)
        b_idx = torch.arange(B, device=dev)[:, None].expand(B, T)
        same_ep = (seg[b_idx, t_fut] == seg) & (t_fut > t_idx + 2)
        G_s = S[b_idx, t_fut]
        G_v = V[b_idx, t_fut]
        gsim = (V.float() * G_v.float()).sum(-1).mean(-1)
        moved = (d_step > 0.03) & ((1.0 - gsim) > 0.15) & same_ep
        hg = torch.ones(B, T, device=dev, dtype=torch.float32)
        drop_prev = torch.rand(B, T, device=dev) < 0.5
        pp = prev_pad.clone()
        pp[drop_prev] = 0
        pp[..., 0] = torch.where(drop_prev, torch.full_like(pp[..., 0], 12), pp[..., 0])
        hs_sense = sense.clone()
        hs_sense[..., 2] = gsim
        hs_sense[..., 3] = 0.0
        hs_sense[..., 4] = 1.0
        return G_s, G_v, hg, pp, hs_sense, moved

    def hindsight_loss_from_logits(self, sl, bl, pad, prev_pad, moved):
        if not bool(moved.any()):
            return sl.new_zeros((), dtype=torch.float32), sl.new_zeros((), dtype=torch.float32)
        B, T = pad.shape[:2]
        sw = (pad[..., 0] != prev_pad[..., 0]).float()
        w = moved.float() * (1.0 + sw)
        ws = w.sum().clamp(min=1.0)
        l_s = (F.cross_entropy(sl.reshape(-1, self.n_stick), pad[..., 0].reshape(-1).long().clamp(max=self.n_stick - 1), reduction="none", label_smoothing=0.1).view(B, T) * w).sum() / ws
        l_b = (F.binary_cross_entropy_with_logits(bl, (pad[..., 1:1 + self.nb] > 0).float(), reduction="none").mean(-1) * w).sum() / ws
        acc = ((sl.argmax(-1) == pad[..., 0].long().clamp(max=self.n_stick - 1)).float() * moved.float()).sum() / moved.float().sum().clamp(min=1.0)
        return l_s + 0.5 * l_b, acc


class EpisodicViewMemory:
    def __init__(self, n_envs, cap=128, d=128, device="cuda"):
        self.n, self.cap, self.d, self.dev = int(n_envs), int(cap), int(d), torch.device(device)
        self.buf = torch.zeros(self.n, self.cap, 64, self.d, dtype=torch.float16, device=self.dev)
        self.raw = torch.zeros(self.n, self.cap, 64, self.d, dtype=torch.float16, device=self.dev)
        self.count = torch.zeros(self.n, dtype=torch.long, device=self.dev)
        self.ptr = torch.zeros(self.n, dtype=torch.long, device=self.dev)
        self.last_v = torch.zeros(self.n, 64, self.d, dtype=torch.float32, device=self.dev)
        self.has_last = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        self.idx_arange = torch.arange(self.n, device=self.dev)

    def reset(self, mask=None):
        if mask is None:
            self.count.zero_(); self.ptr.zero_(); self.has_last.zero_()
        else:
            m = torch.as_tensor(mask, device=self.dev).bool()
            self.count[m] = 0; self.ptr[m] = 0; self.has_last[m] = False

    @torch.no_grad()
    def step(self, S, V, store=True, add_thresh=0.22):
        # V: (B, 64, d) unit float32, S: (B, 64, d) normed float32
        d_step = torch.where(self.has_last, 1.0 - (V * self.last_v).sum(-1).mean(-1), torch.zeros(self.n, device=self.dev))
        self.last_v.copy_(V)
        self.has_last.fill_(True)
        has_mem = self.count > 0
        # Blended token-wise + global pooled similarity resists in-place camera-wiggle novelty exploits
        sim_tok = torch.einsum("bkd,bmkd->bm", V.half(), self.buf).float().div_(64.0)
        vp = F.normalize(V.mean(1), dim=-1).half()
        bp = F.normalize(self.buf.float().mean(2), dim=-1).half()
        sim_pool = torch.einsum("bd,bmd->bm", vp, bp).float()
        sim_all = 0.65 * sim_tok + 0.35 * sim_pool
        valid = torch.arange(self.cap, device=self.dev)[None] < self.count[:, None]
        sim_max = sim_all.masked_fill(~valid, -1.0).amax(dim=1)
        d_novel = torch.where(has_mem, (1.0 - sim_max).clamp(0.0, 2.0), torch.zeros(self.n, device=self.dev))
        if store is not False:
            s_mask = True if store is True else torch.as_tensor(store, device=self.dev, dtype=torch.bool)
            should_add = (~has_mem) | (s_mask & (d_novel >= add_thresh) & (d_step >= 0.03) & (self.count < self.cap))
            if bool(should_add.any()):
                ii = should_add.nonzero().squeeze(1)
                pp = self.ptr[ii]
                self.buf[ii, pp] = V[ii].half()
                self.raw[ii, pp] = S[ii].half()
                self.ptr[ii] = (pp + 1) % self.cap
                self.count[ii] = (self.count[ii] + 1).clamp(max=self.cap)
        return d_step, d_novel

    @torch.no_grad()
    def sample_past(self, mask, min_age=3, max_age=24):
        # Sample a past keyframe stored in this episode (only where count >= min_age + 1)
        ii = mask.nonzero().squeeze(1)
        if len(ii) == 0:
            return ii, None, None
        cnt = self.count[ii]
        ok = cnt >= (min_age + 1)
        ii = ii[ok]
        if len(ii) == 0:
            return ii, None, None
        cnt = self.count[ii]
        hi = torch.minimum(cnt - 1, torch.full_like(cnt, max_age))
        age = min_age + (torch.rand(len(ii), device=self.dev) * (hi - min_age + 1).float()).long().clamp(max=max_age)
        slot = (self.ptr[ii] - 1 - age) % self.cap
        return ii, self.raw[ii, slot].float(), self.buf[ii, slot].float()
