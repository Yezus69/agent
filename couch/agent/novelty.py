import torch
import torch.nn.functional as F


class Novelty:
    def __init__(self, n, d=768, tau=0.1, beta=0.01, cap=100000, shuffle=False, device="cuda"):
        self.protos, self.count = torch.zeros(cap, d, device=device), torch.zeros(cap, device=device)
        self.seen = torch.zeros(n, cap, dtype=torch.bool, device=device)
        self.n, self.size, self.tau, self.beta, self.cap, self.shuffle = n, 0, tau, beta, cap, shuffle

    def cells(self, x):
        best, idx = (x @ self.protos[:self.size].T).max(1) if self.size else (torch.full((len(x),), -1.0, device=x.device), torch.zeros(len(x), dtype=torch.long, device=x.device))
        for i in torch.nonzero(1 - best > self.tau).flatten().tolist():
            if self.size:
                b, j = (self.protos[:self.size] @ x[i]).max(0)
                if 1 - b <= self.tau or self.size >= self.cap:
                    idx[i] = j
                    continue
            self.protos[self.size], idx[i], self.size = x[i], self.size, self.size + 1
        return idx

    def __call__(self, cls, clear):
        clear = torch.as_tensor(clear, device=self.seen.device)
        self.seen[clear] = False
        idx, rows = self.cells(F.normalize(cls.float(), dim=-1)), torch.arange(self.n, device=self.seen.device)
        first = ~self.seen[rows, idx]
        pay = self.beta * first * (1 + self.count[idx]).rsqrt() * ~clear
        self.seen[rows, idx] = True
        self.count.index_add_(0, idx[first], torch.ones(int(first.sum()), device=self.count.device))
        return pay.roll(self.n // 2) if self.shuffle else pay

    def state(self):
        return {"protos": self.protos[:self.size].cpu(), "count": self.count[:self.size].cpu(), "tau": self.tau}

    def load(self, s):
        self.size = len(s["protos"])
        self.protos[:self.size], self.count[:self.size] = s["protos"].to(self.protos), s["count"].to(self.count)
