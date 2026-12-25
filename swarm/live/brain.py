"""One transformer with random weights that lives in N games at once and remembers the last MEM moments of each: keys and values stay on the card in a ring.
python brain.py [N ...]: its own speed, without games. Brain(n).step(x, new) -> pads (n, 18), both float32 on the card; x: (n, SEES). new: bool (n), a game that has just begun remembers nothing. The same seed gives the same weights."""
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

SEES, PADS, MEM = 384, 18, 1500


class Brain(nn.Module):
    def __init__(self, n, width=384, layers=4, heads=6, kv=6, mem=MEM, sees=SEES, card="cuda", fast=True, seed=0, shared=None, dtype=torch.float16, dice=False):
        """kv: how many heads of keys and values are kept (6 or 1); fewer than heads: several heads look into the same ones, and less memory is read every moment. shared: another Brain, whose weights are used: one brain, two halves of the games. fast: recorded once as a CUDA graph.
        dice: the pad is drawn from what the net says, as a living brain would; without, a random net holds the same buttons for ever and many worlds stand still"""
        super().__init__()
        torch.manual_seed(seed)
        self.n, self.w, self.h, self.kv, self.d, self.mem = n, width, heads, kv, width // heads, mem
        L = lambda a, b: nn.Linear(a, b, bias=False)
        hidden = round(4 * width + (2 * width * (1 - kv / heads)) / 2)  # what fewer keys save goes into the middle layer: always about 7 million weights
        self.eye, self.hand = nn.Linear(sees, width), nn.Linear(width, PADS)
        self.q, self.k, self.v, self.o, self.up, self.down = (nn.ModuleList(L(a, b) for _ in range(layers)) for a, b in ((width, width), (width, kv * self.d), (width, kv * self.d), (width, width), (width, hidden), (hidden, width)))
        self.n1, self.n2 = (nn.ModuleList(nn.LayerNorm(width) for _ in range(layers)) for _ in range(2))
        self.to(card, dtype)
        self.dtype, self.weights = dtype, sum(p.numel() for p in self.parameters())
        if shared is not None:
            for m in ("eye", "hand", "q", "k", "v", "o", "up", "down", "n1", "n2"):
                setattr(self, m, getattr(shared, m))
        z = lambda *s, **k: torch.zeros(*s, device=card, **k)
        self.K, self.V = ([z(n, kv, mem, self.d, dtype=dtype) for _ in range(layers)] for _ in range(2))
        self.known = z(n, 1, 1, mem, dtype=torch.bool)
        self.t = z(1, dtype=torch.long)
        self.freq = 10000.0 ** (-torch.arange(0, self.d, 2, device=card) / self.d)
        self.x, self.new, self.graph, self.masked, self.dice = z(n, sees), z(n, dtype=torch.bool), None, True, dice
        if fast:
            self._record()
        self.forget()

    @torch.inference_mode()
    def _record(self):
        for _ in range(3):
            self._think(self.x, self.new)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.out = self._think(self.x, self.new)

    @torch.inference_mode()
    def full(self):
        """Every game has mem moments behind it: from here on nothing has to be masked, and nothing is forgotten (no new=). What it remembers stays, clock and all"""
        assert self.known.all(), "not every game has filled its ring yet"
        self.masked = False
        if self.graph is not None:  # recording really thinks three times: what that overwrites in the ring is put back
            at = (self.t + torch.arange(3, device=self.t.device)) % self.mem
            t, K, V = self.t.clone(), [k[:, :, at].clone() for k in self.K], [v[:, :, at].clone() for v in self.V]
            self._record()
            self.t.copy_(t)
            for new, old in ((self.K, K), (self.V, V)):
                for a, b in zip(new, old):
                    a[:, :, at] = b

    def forget(self):
        with torch.inference_mode():
            [a.zero_() for a in (*self.K, *self.V, self.known, self.t)]

    def _turn(self, x, c, s):  # where in time: turned by the moment's number when it is written, so the ring may lie in any order
        p, q = x.chunk(2, -1)
        return torch.cat([p * c - q * s, p * s + q * c], -1)

    def _think(self, x, new):
        n, at = self.n, self.t % self.mem
        if self.masked:
            self.known.logical_and_(~new[:, None, None, None])
            self.known.index_fill_(3, at, True)
        a = self.t * self.freq
        c, s = a.cos().to(self.dtype), a.sin().to(self.dtype)
        h = self.eye(torch.nan_to_num(x).clamp(-1000, 1000).mul(0.01).to(self.dtype))[:, None]
        for i in range(len(self.q)):
            y = self.n1[i](h)
            f = lambda z, m: z.view(n, m, 1, self.d)
            q = self._turn(f(self.q[i](y), self.h), c, s)
            self.K[i].index_copy_(2, at, self._turn(f(self.k[i](y), self.kv), c, s))
            self.V[i].index_copy_(2, at, f(self.v[i](y), self.kv))
            q = q.view(n, self.kv, self.h // self.kv, self.d)  # heads that share keys ask together
            a = F.scaled_dot_product_attention(q, self.K[i], self.V[i], attn_mask=self.known if self.masked else None)
            h = h + self.o[i](a.reshape(n, 1, self.w))
            h = h + self.down[i](F.gelu(self.up[i](self.n2[i](h))))
        self.t += 1
        y = self.hand(h[:, 0]).float()
        if self.dice:
            return torch.cat([(y[:, :4] + torch.randn_like(y[:, :4])).tanh(), (torch.rand_like(y[:, 4:]) < (y[:, 4:] - 2).sigmoid()).float()], 1)
        return torch.cat([y[:, :4].tanh(), (y[:, 4:] > 0).float()], 1)  # two sticks -1..1, fourteen buttons 0 or 1

    @torch.inference_mode()
    def step(self, x, new=None):
        """What comes back is overwritten by the next step"""
        self.x.copy_(x, non_blocking=True)
        assert self.masked or new is None
        self.new.zero_() if new is None else self.new.copy_(new, non_blocking=True)
        if self.graph is None:
            return self._think(self.x, self.new)
        self.graph.replay()
        return self.out


if __name__ == "__main__":
    for n in map(int, sys.argv[1:] or (72, 144)):
        for kv in (6, 1):
            b, x = Brain(n, kv=kv), torch.randn(n, SEES).pin_memory()
            for _ in range(MEM):
                b.step(x.cuda(non_blocking=True)).cpu()
            b.full()
            t, k = time.time(), 0
            while time.time() - t < 1.5:
                b.step(x.cuda(non_blocking=True)).cpu()
                k += 1
            s = (time.time() - t) / k
            print(f"{n} games, {kv} heads of keys and values, {b.weights / 1e6:.2f} M weights: {s * 1e3:.2f} ms a moment, {n / s:,.0f} moments/s, {torch.cuda.memory_allocated() / 1e9:.1f} GB", flush=True)
            del b
            torch.cuda.empty_cache()
