import numpy as np
import torch


class FrontierReplayBuffer:
    """Compact CPU prioritized replay buffer of own frontier/breakthrough windows (H3-strict).

    Stores highest-value trajectory windows (S, M, V, ppad, pad, u, xy, sense, seg, d_step)
    so rare breakthroughs (scene entries, frontier expansions, HUD rewards) are rehearsed 50x+
    into the goal-free policy instead of discarded after 3 on-policy PPO epochs.
    """

    def __init__(self, cap=64):
        self.cap = int(cap)
        self.items = []  # list of (priority, seq_id, dict_of_cpu_tensors)
        self.seq = 0

    def __len__(self):
        return len(self.items)

    def add(self, priority, data):
        p = float(priority)
        if p <= 0.0:
            return
        self.seq += 1
        cpu_data = {k: v.detach().cpu() if torch.is_tensor(v) else v for k, v in data.items()}
        if len(self.items) < self.cap:
            self.items.append((p, self.seq, cpu_data))
        else:
            # Replace lowest-priority item if strictly higher
            min_i = int(np.argmin([it[0] for it in self.items]))
            if p > self.items[min_i][0]:
                self.items[min_i] = (p, self.seq, cpu_data)

    def sample(self, batch_size, device):
        n = len(self.items)
        if n == 0:
            return None
        ps = np.array([max(it[0], 1e-4) for it in self.items], dtype=np.float64)
        # Tempered priority sampling (alpha = 0.7) keeps diversity while favoring top breakthroughs
        probs = ps ** 0.7
        probs /= probs.sum()
        idx = np.random.choice(n, size=min(batch_size, n), replace=(batch_size > n), p=probs)
        keys = self.items[0][2].keys()
        out = {}
        for k in keys:
            out[k] = torch.stack([self.items[i][2][k] for i in idx], dim=0).to(device, non_blocking=True)
        out["priority"] = torch.tensor([self.items[i][0] for i in idx], dtype=torch.float32, device=device)
        return out
