import numpy as np


class Graph:
    def __init__(self, theta=0.8, horizon=30):
        self.theta, self.horizon = theta, horizon
        self.C = np.zeros((0, 128), np.float32)
        self.visits = np.zeros(0, int)
        self.born = np.zeros(0, int)
        self.reach = np.zeros(0, np.float32)
        self.tried = np.zeros(0, int)
        self.found = np.zeros(0, int)
        self.stale = np.zeros(0, int)
        self.edges = {}
        self.clock = 0

    def assign(self, e):
        if len(self.C):
            s = self.C @ e
            k = int(s.argmax())
            if s[k] >= self.theta:
                return k, False
        self.C = np.vstack([self.C, e[None]])
        for name in ("visits", "born", "tried", "found", "stale"):
            setattr(self, name, np.append(getattr(self, name), 0))
        self.reach = np.append(self.reach, np.inf)
        self.born[-1] = self.clock
        return len(self.C) - 1, True

    def add(self, E, since, seg, cut=False):
        nodes, new = [], []
        for e in E:
            k, n = self.assign(e)
            nodes.append(k)
            new.append(n)
            self.clock += 1
        nodes, new = np.array(nodes), np.array(new)
        for i, k in enumerate(nodes):
            self.visits[k] += 1
            self.reach[k] = min(self.reach[k], since[i])
            j = i + 1
            if j < len(nodes) and seg[j] == seg[i] and nodes[j] != k:
                key = (int(k), int(nodes[j]))
                self.edges[key] = min(self.edges.get(key, np.inf), since[j] - since[i])
            end = i + 1 + self.horizon
            ahead = new[i + 1:end][seg[i + 1:end] == seg[i]]
            if cut and not ahead.any() and end > len(nodes) and seg[i] == seg[-1]:
                continue
            self.tried[k] += 1
            if ahead.any():
                self.found[k] += 1
                self.stale[k] = 0
            else:
                self.stale[k] += 1
        return nodes, new

    def frontier(self, prior=None):
        yield_ = (self.found + 1) / (self.tried + 2)
        score = yield_ / np.sqrt(1 + self.visits) / (1 + self.stale) ** 0.5
        return score if prior is None else score * prior
