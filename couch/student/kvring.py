import torch
import torch.nn.functional as F_
from torch import nn


def rope(x, rel):
    dh = x.shape[-1]
    inv = 10000.0 ** (-torch.arange(0, dh, 2, device=x.device).float() / dh)
    ang = rel.float()[:, None, :, None] * inv
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x.float().chunk(2, -1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)


def heads(x, H):
    return x.view(*x.shape[:2], H, -1).transpose(1, 2)


class KVRing(nn.Module):
    def __init__(self, d_in=5120, d=512, L=128, heads=8):
        super().__init__()
        self.d, self.L, self.heads = d, L, heads
        self.s = nn.Linear(d_in, d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.norm = nn.RMSNorm(d)
        self.wy = nn.Linear(d, 3 * d, bias=False)
        self.ux = nn.Linear(d, 2 * d, bias=False)
        self.ug = nn.Linear(d, d, bias=False)

    def init_state(self, B, device):
        k = torch.zeros(B, self.L, self.d, device=device)
        t = torch.zeros(B, self.L, dtype=torch.long, device=device)
        valid = torch.zeros(B, self.L, dtype=torch.bool, device=device)
        return k, k.clone(), t, valid, torch.zeros(B, dtype=torch.long, device=device)

    def step(self, hz_sg, t, state):
        s_prime, state = self(hz_sg[:, None], t[:, None], state)
        return s_prime[:, 0], state

    def forward(self, hz_sg, t, state):
        k, v, tk, valid, pos = state
        B, T, H, L = *hz_sg.shape[:2], self.heads, self.L
        dh = self.d // H
        s = self.s(hz_sg)
        q, kt, vt = self.qkv(s).chunk(3, -1)
        i = torch.arange(T, device=t.device)
        age = (torch.arange(L, device=t.device)[None] - pos[:, None]) % L
        vis0 = valid[:, None] & (age[:, None] > i[None, :, None])
        vis1 = (i[:, None] >= i[None]) & (i[:, None] - i[None] < L)
        vis = torch.cat([vis0, vis1[None].expand(B, -1, -1)], -1)
        ref = t[:, :1]
        kr = rope(heads(torch.cat([k, kt.to(k.dtype)], 1), H), torch.cat([tk, t], 1) - ref)
        qr = rope(heads(q, H), t - ref)
        att = (qr @ kr.transpose(-1, -2)) / dh**0.5
        w = F_.softmax(att.masked_fill(~vis[:, None], -1e4), -1)
        m = (w.to(v.dtype) @ heads(torch.cat([v, vt.to(v.dtype)], 1), H)).transpose(1, 2).reshape(B, T, self.d)
        y = self.norm(m)
        wr, wz, wg = self.wy(y).chunk(3, -1)
        ur, uz = self.ux(s).chunk(2, -1)
        r = torch.sigmoid(wr + ur)
        z = torch.sigmoid(wz + uz - 2.0)
        s_prime = (1 - z) * s + z * torch.tanh(wg + self.ug(r * s))
        j = i[max(0, T - L) :]
        ar, slot = torch.arange(B, device=t.device)[:, None], (pos[:, None] + j) % L
        state = (
            k.index_put((ar, slot), kt[:, j].to(k.dtype)),
            v.index_put((ar, slot), vt[:, j].to(v.dtype)),
            tk.index_put((ar, slot), t[:, j]),
            valid.index_put((ar, slot), torch.ones_like(slot, dtype=torch.bool)),
            (pos + T) % L,
        )
        return s_prime, state
