import math

import numpy as np
import torch
import torch.nn.functional as F

from couch.adapter.base import stick_cell, stick_dir

HORIZON = 100
SURE = 3.0
KEEP, FIXED, REVERSE = 0, 1, 2


def toward(dx, dy, cells):
    return max((c for c in range(cells) if stick_dir(c)[2] == 2), key=lambda c: stick_dir(c)[0] * dx + stick_dir(c)[1] * dy)


def compile_moves(moves, buttons):
    out = []
    for m in moves:
        L = int(m["ticks"])
        s = m.get("stick", "keep")
        mode = KEEP if s == "keep" else REVERSE if s == "reverse" else FIXED
        press = np.zeros((L, len(buttons)), np.uint8)
        for b, at, n in m.get("press", []):
            press[int(at):int(at) + int(n), buttons.index(b)] = 1
        out.append((m["name"], mode, stick_cell("" if s == "center" else s) if mode == FIXED else 0, press))
    return out


class Trials:
    def __init__(self, moves, buttons, n, cells, seed, rate, places):
        self.moves, self.n, self.cells, self.rate = compile_moves(moves, list(buttons)), n, cells, rate
        self.rng = np.random.default_rng(seed)
        self.move, self.k, self.keep = np.full(n, -1), np.zeros(n, np.int64), np.zeros(n, np.int64)
        M = len(self.moves)
        self.table = {"n": np.full((places, M), 1e9), "gain": np.full((places, M), -1.0), "sd": np.ones(places)}
        self.cost = np.array([len(m[3]) / HORIZON for m in self.moves])
        self.back = np.array([toward(-stick_dir(c)[0], -stick_dir(c)[1], cells) if stick_dir(c)[2] else c for c in range(cells)])

    def pick(self, place):
        t = self.table
        score = t["gain"][place] + t["sd"][place] * (self.rng.standard_normal(len(self.moves)) / np.sqrt(t["n"][place] + 1.0) - self.cost)
        m = int(score.argmax())
        return m if score[m] > 0 else -1

    def step(self, ok, place, prev_pad, pad, fresh, mu, na, drawn, held):
        opt = np.zeros(self.n, np.int8)
        self.move[~ok] = -1
        for i in np.flatnonzero(ok):
            if self.move[i] < 0:
                if self.rng.random() >= self.rate:
                    continue
                m = self.pick(int(place[i]))
                if m < 0:
                    continue
                self.move[i], self.k[i], self.keep[i] = m, 0, int(pad[i, 0])
                opt[i] = m + 1
            else:
                opt[i] = -(self.move[i] + 1)
            _, mode, cell, press = self.moves[self.move[i]]
            pad[i, 0] = self.keep[i] if mode == KEEP else self.back[self.keep[i]] if mode == REVERSE else cell
            pad[i, 1:] = press[self.k[i]]
            fresh[i] = opt[i] > 0 or bool((pad[i] != prev_pad[i]).any())
            mu[i, na] = drawn if fresh[i] else held
            self.k[i] += 1
            if self.k[i] >= len(press):
                self.move[i] = -1
        return pad, fresh, mu, opt


def arm_z(table):
    n = np.asarray(table["n"], np.float64)
    return np.where(n > 0, np.asarray(table["gain"]) * np.sqrt(np.maximum(n, 1.0)) / np.asarray(table["sd"])[:, None], 0.0)


class Ledger:
    def __init__(self, places, moves, state=None):
        z = lambda *s: np.zeros(s)
        self.s = state if state is not None and np.asarray(state["n"]).shape == (places, moves) else {"n": z(places, moves), "sum": z(places, moves), "won": z(places, moves), "n0": z(places), "sum0": z(places), "sq0": z(places)}
        if not self.s.get("clean"):
            self.s |= {"n0": z(places), "sum0": z(places), "sq0": z(places), "clean": True}

    def scan(self, tp, lo, hi, body):
        n = hi - HORIZON - 1 - lo
        if n <= 0:
            return lo, []
        r = np.arange(lo, lo + n + HORIZON + 1) % tp.c
        rung, opt = np.asarray(tp.read("rung", r, body), np.int64), np.asarray(tp.read("opt", r, body), np.int64)
        cut, lit = np.cumsum(np.asarray(tp.read("first", r, body), bool)), np.asarray(tp.read("lit", r, body), bool)
        same = (cut[HORIZON:HORIZON + n] == cut[:n]) & lit[:n]
        gain = (rung[HORIZON:HORIZON + n] - rung[:n]).astype(np.float64)
        at = np.clip(rung[:n], 0, len(self.s["n0"]) - 1)
        busy = np.cumsum(opt != 0)
        plain = same & (busy[HORIZON:HORIZON + n] == busy[:n]) & (opt[:n] == 0) & ((lo + np.arange(n)) % 8 == 0)
        np.add.at(self.s["n0"], at[plain], 1.0)
        np.add.at(self.s["sum0"], at[plain], gain[plain])
        np.add.at(self.s["sq0"], at[plain], gain[plain] ** 2)
        mean0 = self.baseline()[0]
        won = []
        for j in np.flatnonzero(same & (opt[:n] > 0)):
            p, m = int(at[j]), int(opt[j] - 1)
            self.s["n"][p, m] += 1
            self.s["sum"][p, m] += gain[j]
            if gain[j] > mean0[p]:
                self.s["won"][p, m] += 1
                won.append((int(lo + j), p, m))
        return lo + n, won

    def baseline(self):
        n0 = np.maximum(self.s["n0"], 1.0)
        mean0 = self.s["sum0"] / n0
        return mean0, np.sqrt(np.maximum(self.s["sq0"] / n0 - mean0 ** 2, 0.0)).clip(min=0.25)

    def table(self):
        mean0, sd0 = self.baseline()
        n = self.s["n"]
        return {"n": n.copy(), "gain": np.where(n > 0, self.s["sum"] / np.maximum(n, 1.0) - mean0[:, None], 0.0), "sd": sd0, "mean0": mean0, "won": self.s["won"].copy()}


def trial_loss(lg, bt, P, table, stick_n, nb):
    T, B = lg.shape[1], lg.shape[0]
    na, dev = stick_n + nb, lg.device
    opt = bt["opt"][:, P:P + T].long()
    rung, cut = bt["rung"].long(), bt["first"].long().cumsum(1)
    idx = torch.arange(T, device=dev)[None].expand(B, T)
    start = torch.where(opt > 0, idx, torch.full_like(idx, -1)).cummax(1).values
    s = start.clamp(min=0)
    e = (s + HORIZON).clamp(max=T)
    mine = (opt != 0) & (start >= 0) & (s + HORIZON <= T) & (cut.gather(1, P + e) == cut.gather(1, P + s)) & bt["lit"][:, P:P + T]
    place = rung.gather(1, P + s).clamp(0, len(table["sd"]) - 1)
    move = (opt.gather(1, s) - 1).clamp(min=0)
    z = torch.as_tensor(arm_z(table), device=dev, dtype=torch.float32)
    mean0 = torch.as_tensor(table["mean0"], device=dev, dtype=torch.float32)
    gain = (rung.gather(1, P + e) - rung.gather(1, P + s)).float()
    w = z[place, move].clamp(0.0, 4.0) * (mine & (gain > mean0[place]) & (z[place, move] > SURE)).float()
    pad, fresh = bt["pad"][:, P:P + T], bt["fresh"][:, P:P + T].float()
    nll = F.binary_cross_entropy_with_logits(lg[..., na].float(), fresh, reduction="none")
    nll = nll + fresh * (F.cross_entropy(lg[..., :stick_n].float().flatten(0, 1), pad[..., 0].long().clamp(0, stick_n - 1).flatten(), reduction="none").view(B, T)
                         + F.binary_cross_entropy_with_logits(lg[..., stick_n:na].float(), (pad[..., 1:1 + nb] > 0).float(), reduction="none").sum(-1))
    paid = (w > 0).float().sum()
    return (w * nll).sum() / bt["lit"][:, P:P + T].float().sum().clamp(min=1.0), {"trial_ticks": float((opt != 0).float().sum()), "trial_paid": float(paid), "trial_w": float(w.sum() / paid.clamp(min=1.0)), "trial_nll": float((w * nll).sum().detach() / w.sum().clamp(min=1e-6))}
