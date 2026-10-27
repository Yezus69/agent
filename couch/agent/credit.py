import collections
import copy
import threading

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.agent.land import pooled


VERSION, HORIZONS, CAPACITY, BATCH = 1, (2, 3, 4, 10), 50000, 64


def features(dyn, h0, pads, length):
    pads = pads[..., :int(length), :]
    if not 0 < int(length) <= pads.shape[-2]:
        raise ValueError("a motor prefix must contain acknowledged pads")
    grid = round(dyn.factors[0] ** 0.5)
    stick = pads[..., 0]
    xy = torch.stack([(stick % grid - grid // 2).float() / (grid // 2), (stick // grid - grid // 2).float() / (grid // 2)], -1)
    signals = torch.cat([xy, pads[..., 1:].float()], -1)
    parts = signals.tensor_split(4, dim=-2)
    summary = torch.stack([p.mean(-2) if p.shape[-2] else torch.zeros_like(signals[..., 0, :]) for p in parts], -2).flatten(-2)
    return torch.cat([pooled(dyn, h0, pads), summary], -1)


class Model(nn.Module):
    def __init__(self, consequence):
        super().__init__()
        source = consequence.net
        self.net = copy.deepcopy(source)
        self.net[0] = nn.Linear(source[0].in_features + 3, source[0].out_features)
        self.net[-1] = nn.Linear(source[-1].in_features, 2)
        with torch.no_grad():
            self.net[0].weight.zero_()
            self.net[0].weight[:, :-3].copy_(source[0].weight)
            self.net[0].bias.copy_(source[0].bias)
            self.net[-1].weight.copy_(-source[-1].weight[:2])
            self.net[-1].bias.copy_(-source[-1].bias[:2])

    def forward(self, x, error, length):
        error = error[:, None].expand(*x.shape[:-1], 2)
        duration = torch.full_like(error[..., :1], float(length) / 10)
        return error + self.net(torch.cat([x, error, duration], -1))

    def scores(self, x, error, length):
        return -self(x, error, length).square().sum(-1)


def dtype(nf):
    return np.dtype([("t", "<i8"), ("body", "<i2"), ("target", "<i8"), ("length", "u1"), ("valid", "?"), ("reason", "u1"),
                     ("interrupted", "?"), ("matched", "?"), ("randomized", "?"), ("pick", "<i2"), ("prop", "<f4"),
                     ("h0", "<f2", (256,)), ("before", "<f4", (2,)), ("after", "<f4", (2,)), ("pads", "i1", (9, nf))])


class Windows:
    def __init__(self, nf):
        self.nf, self.pending, self.owners = nf, [], {}

    def begin(self, t, body, target, h0, error, staged, planned, randomized=False, pick=0, prop=1.0):
        for row in self.pending:
            if row["body"] == body:
                row["interrupted"] = True
        self.pending.append({"t": t, "body": body, "target": target, "h0": np.asarray(h0).copy(), "before": np.asarray(error).copy(),
                             "staged": np.asarray(staged).copy(), "planned": np.asarray(planned).copy(), "pads": [], "valid": True,
                             "interrupted": False, "randomized": randomized, "pick": pick, "prop": prop, "seen": set(), "reason": 0})

    def observe(self, t, ack, continuous, targets, errors, visible, first):
        out = []
        for row in self.pending:
            i, age = row["body"], t - row["t"]
            if age <= 0:
                continue
            row["valid"] &= bool(continuous[i] and not first[i] and targets[i] == row["target"] and visible[i])
            row["reason"] |= (0 if continuous[i] else 1) | (0 if targets[i] == row["target"] else 2) | (0 if visible[i] else 4) | (8 if first[i] else 0)
            if age == 1:
                row["valid"] &= bool(np.array_equal(ack[i], row["staged"]))
                row["reason"] |= 0 if np.array_equal(ack[i], row["staged"]) else 16
            elif age <= max(HORIZONS):
                row["pads"].append(np.asarray(ack[i]).copy())
            for horizon in HORIZONS:
                if age < horizon or horizon in row["seen"]:
                    continue
                row["seen"].add(horizon)
                record = np.zeros((), dtype(self.nf))
                for key in ("t", "body", "target", "h0", "before", "interrupted", "randomized", "pick", "prop", "reason"):
                    record[key] = row[key]
                length = horizon - 1
                record["length"], record["after"] = length, errors[i]
                record["valid"] = row["valid"] and age == horizon and len(row["pads"]) == length
                if age != horizon or len(row["pads"]) != length:
                    record["reason"] |= 32
                if len(row["pads"]) == length:
                    record["pads"][:length] = row["pads"]
                    record["matched"] = np.array_equal(row["pads"], row["planned"][:length])
                out.append(record)
        self.pending = [r for r in self.pending if t - r["t"] < max(HORIZONS)]
        return out


class Learner:
    def __init__(self, consequence, dyn, nf, device, train_device, learn, seed=0, state=None, batch=BATCH, replay=2):
        self.dev, self.tdev, self.learn = torch.device(device), torch.device(train_device), learn
        self.dyn, self.nf = dyn, nf
        self.batch, self.replay = int(batch), int(replay)
        if self.batch < 1 or self.replay < 1:
            raise ValueError("motor batch and replay ratio must be positive")
        self.live = Model(consequence).to(self.tdev)
        self.net = copy.deepcopy(self.live).to(self.dev).eval()
        self.opt = torch.optim.AdamW(self.live.parameters(), lr=3e-4, weight_decay=1e-2)
        self.data, self.size, self.seen, self.used, self.steps = np.zeros(CAPACITY, dtype(nf)), 0, 0, 0, 0
        self.rng, self.inbox, self.lock = np.random.default_rng(seed), collections.deque(), threading.Lock()
        self.enabled, self.sensor_validated, self.loss, self.windows = False, False, None, Windows(nf)
        if state is not None:
            self.restore(state)

    def drain(self):
        with self.lock:
            inbox, self.inbox = self.inbox, collections.deque()
        for row in inbox:
            if row["valid"]:
                self.data[self.seen % CAPACITY] = row
                self.seen += 1
                self.size = min(CAPACITY, self.size + 1)

    def update(self):
        self.drain()
        if not self.learn or not self.sensor_validated or self.size < self.batch or self.used + self.batch > self.replay * self.seen:
            return False
        eligible = np.flatnonzero(self.data[:self.size]["body"] % 4 != 3)
        if len(eligible) < self.batch:
            return False
        rows = self.data[eligible[self.rng.integers(len(eligible), size=self.batch)]]
        self.used += self.batch
        self.live.train()
        loss = 0
        for length in np.unique(rows["length"]):
            batch = rows[rows["length"] == length]
            to = lambda x: torch.as_tensor(x.copy(), device=self.tdev, dtype=torch.float32)
            with torch.no_grad():
                x = features(self.dyn, to(batch["h0"]), torch.as_tensor(batch["pads"].copy(), device=self.tdev, dtype=torch.long)[:, None], int(length))
            loss = loss + len(batch) / self.batch * F.smooth_l1_loss(self.live(x, to(batch["before"]), int(length))[:, 0], to(batch["after"]))
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        self.steps += 1
        self.loss = float(loss.detach())
        if self.steps % 20 == 0:
            self.net = copy.deepcopy(self.live).to(self.dev).eval()
        return True

    @torch.no_grad()
    def scores(self, dyn, h0, pads, error, length):
        return self.net.scores(features(dyn, h0, pads, length), error, length)

    def state(self, full=True):
        self.drain()
        cpu = lambda net: {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        out = {"version": VERSION, "net": cpu(self.net), "live": cpu(self.live), "enabled": self.enabled, "sensor_validated": self.sensor_validated,
               "batch": self.batch, "replay": self.replay,
               "steps": self.steps, "loss": self.loss, "boundary_censored": len(self.windows.pending)}
        if full:
            out["resume"] = {"data": self.data[:self.size].copy(), "seen": self.seen, "used": self.used,
                             "optimizer": copy.deepcopy(self.opt.state_dict()), "rng": copy.deepcopy(self.rng.bit_generator.state)}
        return out

    def restore(self, state):
        if state["version"] != VERSION:
            raise ValueError("incompatible motor credit checkpoint")
        self.batch, self.replay = int(state.get("batch", BATCH)), int(state.get("replay", 2))
        if self.batch < 1 or self.replay < 1:
            raise ValueError("invalid saved motor batch or replay ratio")
        self.net.load_state_dict(state["net"])
        self.live.load_state_dict(state["live"])
        self.enabled, self.sensor_validated, self.steps, self.loss = state["enabled"], state["sensor_validated"], state["steps"], state["loss"]
        if self.enabled and not self.sensor_validated:
            raise ValueError("motor choices require a validated outcome sense")
        if self.learn:
            r = state["resume"]
            if r["data"].dtype != self.data.dtype or len(r["data"]) > CAPACITY:
                raise ValueError("incompatible motor replay")
            self.size, self.seen, self.used = len(r["data"]), r["seen"], r["used"]
            self.data[:self.size] = r["data"]
            self.opt.load_state_dict(r["optimizer"])
            self.rng.bit_generator.state = r["rng"]
