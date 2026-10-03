import copy

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def jpeg(rgb, quality=80):
    return cv2.imencode(".jpg", np.ascontiguousarray(rgb[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


class Novelty:
    def __init__(self, n, d=768, z=64, tau=0.3, beta=0.01, window=50, ring=3000, pairs=100000, cap=100000, warm=2000, every=36000, shuffle=False, device="cuda"):
        self.phi = nn.Sequential(nn.Linear(d, 512), nn.GELU(), nn.Linear(512, z)).to(device)
        self.opt = torch.optim.Adam(self.phi.parameters(), 1e-3)
        self.ring, self.ep = torch.zeros(n, ring, d, dtype=torch.half, device=device), torch.zeros(n, ring, dtype=torch.long, device=device)
        self.pa, self.pb = (torch.zeros(pairs, d, dtype=torch.half, device=device) for _ in range(2))
        self.protos, self.zp = torch.zeros(cap, d, dtype=torch.half, device=device), torch.zeros(cap, z, device=device)
        self.count, self.seen = torch.zeros(cap, device=device), torch.zeros(n, cap, dtype=torch.bool, device=device)
        self.promise, self.chosen, self.uid, self.jpg, self.z = torch.ones(cap, device=device), torch.zeros(cap, device=device), torch.zeros(cap, dtype=torch.long, device=device), {}, None
        self.frozen = copy.deepcopy(self.phi).requires_grad_(False)
        self.episode, self.rows = torch.zeros(n, dtype=torch.long, device=device), torch.arange(n, device=device)
        self.n, self.t, self.size, self.kept, self.loss, self.merged, self.next, self.uids, self.head = n, 0, 0, 0, None, 0, warm, 0, None
        self.tau, self.beta, self.window, self.R, self.M, self.cap, self.every, self.shuffle = tau, beta, window, ring, pairs, cap, every, shuffle

    def embed(self, x):
        with torch.no_grad():
            return torch.cat([F.normalize(self.phi(x[s:s + 8192].float()), dim=-1) for s in range(0, len(x), 8192)]) if len(x) else self.zp[:0]

    def remember(self, k=4):
        span, dev = min(self.t, self.R), self.ring.device
        if span <= self.window + 1:
            return
        i = torch.randint(self.n, (k,), device=dev)
        a = self.t - span + torch.randint(span - self.window, (k,), device=dev)
        p = a + torch.randint(1, self.window + 1, (k,), device=dev)
        ok = self.ep[i, a % self.R] == self.ep[i, p % self.R]
        i, a, p = i[ok], a[ok], p[ok]
        slot = self.kept + torch.arange(len(i), device=dev)
        slot = torch.where(slot < self.M, slot, (torch.rand(len(i), device=dev) * (slot + 1)).long())
        keep = slot < self.M
        self.pa[slot[keep]], self.pb[slot[keep]] = self.ring[i[keep], a[keep] % self.R], self.ring[i[keep], p[keep] % self.R]
        self.kept += len(i)

    def fit(self, steps, batch=256, temp=0.1):
        m = min(self.kept, self.M)
        if m < batch:
            return
        for _ in range(steps):
            j = torch.randint(m, (batch,), device=self.pa.device)
            za, zb = (F.normalize(self.phi(x[j].float()), dim=-1) for x in (self.pa, self.pb))
            loss = F.cross_entropy(za @ zb.T / temp, torch.arange(batch, device=za.device))
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            self.loss = float(loss.detach())
        self.frozen = copy.deepcopy(self.phi).requires_grad_(False)
        self.recluster()

    def recluster(self):
        z = self.embed(self.protos[:self.size])
        lead, keep, home = torch.zeros_like(z), [], torch.zeros(self.size, dtype=torch.long, device=z.device)
        for i in range(self.size):
            if keep:
                b, j = (lead[:len(keep)] @ z[i]).max(0)
                if 1 - b <= self.tau:
                    home[i] = j
                    continue
            lead[len(keep)], home[i] = z[i], len(keep)
            keep.append(i)
        k = len(keep)
        count, chosen = (torch.zeros(k, device=z.device).index_add_(0, home, x[:self.size]) for x in (self.count, self.chosen))
        seen = torch.zeros(self.n, k, device=z.device).index_add_(1, home, self.seen[:, :self.size].float()) > 0
        idx = torch.tensor(keep, dtype=torch.long, device=z.device)
        self.protos[:k], self.zp[:k], self.count[:k], self.chosen[:k], self.seen[:, :k] = self.protos[idx], z[idx], count, chosen, seen
        self.promise[:k], self.uid[:k] = self.promise[idx], self.uid[idx]
        self.count[k:self.size], self.chosen[k:self.size], self.promise[k:self.size], self.seen[:, k:self.size] = 0, 0, 1, False
        self.jpg = {u: self.jpg[u] for u in self.uid[:k].tolist() if u in self.jpg}
        self.merged, self.size = self.merged + self.size - k, k

    def cells(self, z, x, frames=None):
        best, idx = (z @ self.zp[:self.size].T).max(1) if self.size else (torch.full((len(z),), -1.0, device=z.device), torch.zeros(len(z), dtype=torch.long, device=z.device))
        for i in torch.nonzero(1 - best > self.tau).flatten().tolist():
            if self.size:
                b, j = (self.zp[:self.size] @ z[i]).max(0)
                if 1 - b <= self.tau or self.size >= self.cap:
                    idx[i] = j
                    continue
            if frames is not None:
                self.jpg[self.uids] = jpeg(frames[i])
            self.uid[self.size], self.uids, h = self.uids, self.uids + 1, self.head
            self.promise[self.size] = 1.0 if h is None else h[2][(F.normalize(x[i].float(), dim=0) @ h[0] + h[1]).argmax()]
            self.protos[self.size], self.zp[self.size], idx[i], self.size = x[i].half(), z[i], self.size, self.size + 1
        return idx

    def pick(self, z, k=256):
        if not self.size:
            return torch.full((len(z),), -1, dtype=torch.long, device=z.device)
        sim = z @ self.zp[:self.size].T
        sim, top = sim.masked_fill(1 - sim <= self.tau, -2).topk(min(k, self.size), 1)
        w = (self.promise / (1 + self.count).sqrt() / (1 + self.chosen).sqrt())[top] * (sim > -2)
        ok = w.sum(1) > 0
        idx = torch.where(ok, top.gather(1, torch.multinomial(w + ~ok[:, None], 1)).squeeze(1), -1)
        self.chosen.index_add_(0, idx[ok], torch.ones(int(ok.sum()), device=z.device))
        return idx

    def __call__(self, cls, clear, boot, frames=None):
        clear, boot = (torch.as_tensor(v, device=self.ring.device) for v in (clear, boot))
        self.episode += boot
        self.ring[:, self.t % self.R], self.ep[:, self.t % self.R] = cls.half(), self.episode
        self.t += 1
        self.remember()
        self.seen[clear] = False
        if self.t >= self.next:
            self.fit(500 if self.loss is None else 1000)
            self.next = min(3 * self.t, self.t + self.every)
        if self.loss is None:
            return torch.zeros(self.n, device=cls.device)
        self.z = self.embed(cls)
        idx = self.cells(self.z, cls, frames)
        first = ~self.seen[self.rows, idx]
        w = self.promise[idx]
        pay = self.beta * first * torch.where(w > 1, 1.0, (1 + self.count[idx]).rsqrt()) * w * ~clear
        self.seen[self.rows, idx] = True
        self.count.index_add_(0, idx[first], torch.ones(int(first.sum()), device=self.count.device))
        return pay.roll(self.n // 2) if self.shuffle else pay

    def state(self):
        return {"phi": self.phi.state_dict(), "protos": self.protos[:self.size].cpu(), "count": self.count[:self.size].cpu(), "tau": self.tau,
                "promise": self.promise[:self.size].cpu(), "chosen": self.chosen[:self.size].cpu(), "uid": self.uid[:self.size].cpu(), "uids": self.uids, "jpg": dict(self.jpg)}

    def load(self, s):
        self.phi.load_state_dict(s["phi"])
        self.size, self.loss = len(s["protos"]), 0.0
        self.protos[:self.size], self.count[:self.size] = s["protos"].to(self.protos), s["count"].to(self.count)
        self.promise[:self.size], self.chosen[:self.size], self.jpg = s.get("promise", 1.0), s.get("chosen", 0.0), dict(s.get("jpg", {}))
        self.uid[:self.size], self.uids = s.get("uid", torch.arange(self.size)), s.get("uids", self.size)
        self.zp[:self.size], self.frozen = self.embed(self.protos[:self.size]), copy.deepcopy(self.phi).requires_grad_(False)
