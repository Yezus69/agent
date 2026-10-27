import collections
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.agent.motor import onehot


def segments(interval, factors, previous=None):
    if not interval or not interval.get("complete"):
        raise ValueError("incomplete action interval")
    if previous is not None and (interval["generation"] != previous["generation"] or interval["from_ns"] != previous["to_ns"] or interval["from_frame"] != previous["to_frame"]):
        raise ValueError("action interval crossed a boundary")
    cursor, pads, seconds = interval["from_ns"], [], []
    if interval["to_ns"] <= cursor or interval["to_frame"] <= interval["from_frame"]:
        raise ValueError("empty action interval")
    for s in interval["segments"]:
        pad = np.asarray(s["pad"])
        if pad.shape != (len(factors),) or not np.issubdtype(pad.dtype, np.integer) or np.any(pad < 0) or np.any(pad >= factors):
            raise ValueError("invalid applied pad")
        if s["start_ns"] != cursor or s["end_ns"] <= cursor or s["duration_ns"] != s["end_ns"] - cursor:
            raise ValueError("noncontiguous action interval")
        cursor = s["end_ns"]
        pads.append(pad.astype(np.int64))
        seconds.append(s["duration_ns"] / 1e9)
    if not pads or cursor != interval["to_ns"]:
        raise ValueError("incomplete action coverage")
    return np.stack(pads), np.asarray(seconds, np.float32)


class Model(nn.Module):
    def __init__(self, dyn):
        super().__init__()
        self.dyn = copy.deepcopy(dyn).eval()
        for name, p in self.dyn.named_parameters():
            p.requires_grad_(name.startswith(("enc.", "prev.", "h0.", "gru.")))
        self.decode = nn.Sequential(nn.Linear(256, 128 * 4 * 5), nn.SiLU(), nn.Unflatten(1, (128, 4, 5)),
                                    nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.SiLU(), nn.ConvTranspose2d(64, 64, 4, 2, 1))
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)

    def encode(self, tok3, prev, foot3):
        self.dyn.eval()
        p = onehot(prev, self.dyn.factors).flatten(1)
        return self.dyn.init(tok3, p, foot3)

    def advance(self, h, pads, seconds):
        if pads.shape[:2] != seconds.shape or pads.shape[0] != len(h) or (seconds < 0).any() or not torch.isfinite(seconds).all():
            raise ValueError("invalid timed actions")
        p = onehot(pads, self.dyn.factors)
        elapsed = torch.zeros_like(seconds[:, :1])
        for j in range(pads.shape[1]):
            elapsed = elapsed + seconds[:, j:j + 1]
            finish = torch.ones_like(elapsed, dtype=torch.bool) if j + 1 == pads.shape[1] else ((pads[:, j] != pads[:, j + 1]).any(-1, keepdim=True) | (seconds[:, j + 1:j + 2] == 0))
            gru = self.dyn.gru
            ir, iz, inn = F.linear(p[:, j], gru.weight_ih_l0, gru.bias_ih_l0).chunk(3, -1)
            hr, hz, hn = F.linear(h, gru.weight_hh_l0, gru.bias_hh_l0).chunk(3, -1)
            proposal = torch.tanh(inn + torch.sigmoid(ir + hr) * hn)
            update = torch.sigmoid(iz + hz)
            next_h = (1 - update) * proposal + update * h
            amount = -torch.expm1(-elapsed / 0.1)
            h = torch.where(finish, h + amount * (next_h - h), h)
            elapsed = torch.where(finish, 0, elapsed)
        return h

    def predict(self, tok3, prev, foot3, pads, seconds):
        h = self.advance(self.encode(tok3, prev, foot3), pads, seconds)
        delta = F.interpolate(self.decode(h), size=(15, 20), mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
        return tok3[:, -1].float() / 64 + delta

    def candidates(self, tok3, prev, foot3, pads, seconds, goal):
        b, k, t, nf = pads.shape
        repeat = lambda x: x[:, None].expand(b, k, *x.shape[1:]).reshape(b * k, *x.shape[1:])
        prediction = self.predict(repeat(tok3), repeat(prev), repeat(foot3), pads.reshape(b * k, t, nf), seconds.reshape(b * k, t))
        return -(prediction.view(b, k, 15, 20, 64) - goal[:, None]).square().mean((-3, -2, -1))


def batch(rows, device):
    n, length, nf = len(rows), max(len(r["pads"]) for r in rows), rows[0]["pads"].shape[-1]
    pads, seconds = np.zeros((n, length, nf), np.int64), np.zeros((n, length), np.float32)
    for j, row in enumerate(rows):
        k = len(row["pads"])
        pads[j, :k], seconds[j, :k] = row["pads"], row["seconds"]
    out = {k: torch.as_tensor(np.stack([r[k] for r in rows]), device=device) for k in ("tok3", "prev", "foot3", "target")}
    out["pads"], out["seconds"] = torch.as_tensor(pads, device=device), torch.as_tensor(seconds, device=device)
    out["foot3"] = out["foot3"].float()
    return out


class Learner:
    def __init__(self, dyn, device="cpu", seed=0, batch=16, replay=8, shuffle=False, state=None):
        self.device, self.batch, self.replay, self.shuffle = torch.device(device), int(batch), int(replay), bool(shuffle)
        if self.device.type == "cuda":
            torch.use_deterministic_algorithms(True)
        if self.batch < 2 or self.replay < 1:
            raise ValueError("invalid replay budget")
        devices = [self.device.index or 0] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            self.net = Model(dyn).to(self.device).eval()
        self.opt = torch.optim.AdamW([p for p in self.net.parameters() if p.requires_grad], lr=1e-4, weight_decay=1e-2)
        self.rng = np.random.default_rng(seed)
        self.shuffle_rng = np.random.default_rng(seed + 1)
        self.data, self.steps, self.used, self.loss = [], 0, 0, None
        self.last_trace = None
        if state is not None:
            self.restore(state)

    def add(self, row):
        row = copy.deepcopy(row)
        if len(row["pads"]) != len(row["seconds"]) or not len(row["pads"]) or not np.isfinite(row["seconds"]).all() or np.any(row["seconds"] <= 0):
            raise ValueError("invalid replay durations")
        if row["tok3"].shape != (3, 15, 20, 64) or row["target"].shape != (15, 20, 64) or not np.isfinite(row["foot3"]).all():
            raise ValueError("invalid observation replay")
        self.data.append(row)

    def update(self):
        if len(self.data) < self.batch or self.used + self.batch > self.replay * len(self.data):
            return False
        indexes = self.rng.integers(0, len(self.data), self.batch)
        rows = [self.data[i] for i in indexes]
        x = batch(rows, self.device)
        if self.shuffle:
            lengths = np.asarray([len(r["pads"]) for r in rows])
            original = x["pads"].clone()
            for length in np.unique(lengths):
                at = np.flatnonzero(lengths == length)
                order = self.shuffle_rng.permutation(at)
                x["pads"][at, 1:] = original[order, 1:]
        prediction = self.net.predict(x["tok3"], x["prev"], x["foot3"], x["pads"], x["seconds"])
        loss = F.mse_loss(prediction, x["target"].float() / 64)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
        gradients = {name: float(sum(p.grad.square().sum() for k, p in self.net.named_parameters() if k.startswith(name) and p.grad is not None).sqrt())
                     for name in ("dyn.enc", "dyn.gru", "decode")}
        self.opt.step()
        self.steps, self.used, self.loss = self.steps + 1, self.used + self.batch, float(loss.detach())
        self.last_trace = {"indexes": indexes.tolist(), "loss": self.loss, "gradients": gradients}
        return True

    def state(self):
        cpu = lambda x: {k: v.detach().cpu().clone() for k, v in x.items()}
        return {"version": 1, "model": cpu(self.net.state_dict()), "optimizer": copy.deepcopy(self.opt.state_dict()),
                "data": copy.deepcopy(self.data), "rng": copy.deepcopy(self.rng.bit_generator.state), "shuffle_rng": copy.deepcopy(self.shuffle_rng.bit_generator.state), "steps": self.steps, "used": self.used,
                "batch": self.batch, "replay": self.replay, "shuffle": self.shuffle, "loss": self.loss}

    def restore(self, state):
        if state["version"] != 1 or state["shuffle"] != self.shuffle:
            raise ValueError("incompatible consequence continuation")
        self.net.load_state_dict(state["model"])
        self.opt.load_state_dict(copy.deepcopy(state["optimizer"]))
        self.data, self.rng.bit_generator.state = copy.deepcopy(state["data"]), copy.deepcopy(state["rng"])
        self.shuffle_rng.bit_generator.state = copy.deepcopy(state["shuffle_rng"])
        self.steps, self.used, self.loss = state["steps"], state["used"], state["loss"]
        self.batch, self.replay = state["batch"], state["replay"]


class Stream:
    def __init__(self, factors, n, emit, horizons=(0.3, 1.0)):
        self.factors, self.n, self.emit, self.horizons = list(factors), n, emit, horizons
        self.pending = [[] for _ in range(n)]
        self.boundaries = [None] * n
        self.intervals = None
        self.ack_tick = None
        self.counts = collections.Counter()

    def acknowledge_intervals(self, tick, intervals):
        if len(intervals) != self.n:
            raise ValueError("interval body count changed")
        self.intervals = copy.deepcopy(intervals)
        self.ack_tick = int(tick)

    def observe(self, t, tok3, prev, foot3, first):
        intervals, self.intervals = self.intervals, None
        for i in range(self.n):
            interval = None if intervals is None else intervals[i]
            try:
                if first[i] or self.ack_tick != t - 1:
                    raise ValueError("new episode")
                pads, seconds = segments(interval, self.factors, self.boundaries[i])
            except ValueError:
                self.counts["censored"] += len(self.pending[i])
                self.pending[i] = []
            else:
                for row in self.pending[i]:
                    row["pads"].extend(pads)
                    row["seconds"].extend(seconds)
                    elapsed = sum(row["seconds"])
                    for horizon in self.horizons:
                        if horizon not in row["seen"] and elapsed + 1e-7 >= horizon:
                            out = {k: row[k] for k in ("tok3", "prev", "foot3", "body", "t")}
                            out |= {"pads": np.asarray(row["pads"]), "seconds": np.asarray(row["seconds"], np.float32),
                                    "target": np.asarray(tok3[i, -1]).copy(), "horizon": horizon, "elapsed": elapsed}
                            self.emit(out)
                            row["seen"].add(horizon)
                            self.counts["rows"] += 1
                self.pending[i] = [r for r in self.pending[i] if len(r["seen"]) < len(self.horizons)]
            self.boundaries[i] = copy.deepcopy(interval) if interval and interval.get("complete") else None
            self.pending[i].append({"tok3": np.asarray(tok3[i]).copy(), "prev": np.asarray(prev[i]).copy(), "foot3": np.asarray(foot3[i]).copy(),
                                    "pads": [], "seconds": [], "seen": set(), "body": i, "t": t})


class Online:
    def __init__(self, dyn, n, device, train_device, learn, seed=0, state=None, shuffle=False):
        self.device, self.learn = torch.device(device), learn
        self.learner = Learner(dyn, train_device, seed, state=None if state is None else state["learner"], shuffle=shuffle)
        self.net = copy.deepcopy(self.learner.net).to(self.device).eval()
        self.inbox, self.goals = collections.deque(), {}
        self.enabled = False if state is None else state["enabled"]
        if state is not None:
            self.net.load_state_dict(state["published"])
            self.goals = copy.deepcopy(state["goals"])
        self.stream = Stream(dyn.factors, n, self.inbox.append)

    def set_goal(self, body, remembered_row):
        self.goals[int(body)] = self.learner.data[int(remembered_row)]["target"].copy()

    def update(self):
        if not self.learn:
            self.inbox.clear()
            return False
        while self.inbox:
            self.learner.add(self.inbox.popleft())
        changed = self.learner.update()
        if changed and self.learner.steps % 50 == 0:
            self.net = copy.deepcopy(self.learner.net).to(self.device).eval()
        return changed

    @torch.no_grad()
    def choose(self, body, tok3, prev, foot3, staged, candidates):
        if not self.enabled or body not in self.goals:
            return None
        candidates = candidates[:, :9]
        pads = torch.cat([staged[None, None].expand(len(candidates), 1, -1), candidates], 1)[None]
        seconds = torch.full(pads.shape[:3], .1, device=pads.device)
        goal = torch.as_tensor(self.goals[body], device=pads.device).float()[None] / 64
        return int(self.net.candidates(tok3[None], prev[None], foot3[None], pads, seconds, goal)[0].argmax())

    def state(self):
        while self.inbox:
            self.learner.add(self.inbox.popleft())
        return {"learner": self.learner.state(), "published": {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()},
                "enabled": self.enabled, "goals": copy.deepcopy(self.goals), "boundary_censored": sum(map(len, self.stream.pending))}
