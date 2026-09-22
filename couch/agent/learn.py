import hashlib
import json

import numpy as np
import torch
import torch.nn.functional as F

from couch.agent.s1 import Critic


def prepare(data, split_seed=0):
    order = np.lexsort(tuple(data[k] for k in ("tick", "ep", "env", "session")))
    fields = ("visual", "match", "pad", "valid", "session", "env", "ep", "tick", "ns", "probe", "goal", "attempt", "goal_name", "context")
    data = {k: v[order] if k in fields else v for k, v in data.items()}
    n = len(order)
    centers = np.arange(4, max(4, n - 5))
    if len(centers):
        windows = centers[:, None] + np.arange(-4, 6)
        good = data["valid"][windows].all(1) & (np.diff(data["tick"][windows], axis=1) == 1).all(1)
        for key in ("session", "env", "ep"):
            good &= (data[key][windows] == data[key][centers, None]).all(1)
        elapsed = np.diff(data["ns"][windows], axis=1)
        good &= ((elapsed >= 50_000_000) & (elapsed <= 150_000_000)).all(1)
        centers = centers[good]
    episodes = np.stack([data[k][centers] for k in ("session", "env", "ep")], 1)
    unique, inverse = np.unique(episodes, axis=0, return_inverse=True)
    selected = np.array([int.from_bytes(hashlib.blake2b(np.asarray([split_seed, *episode], dtype="<i8").tobytes(), digest_size=8).digest(), "little") % 5 == 0 for episode in unique], dtype=bool)
    held = selected[inverse]
    probe = data.get("probe", np.zeros(n, np.int64))
    complete_probe = (probe[centers + 1] > 0) & (probe[centers] != probe[centers + 1])
    complete_probe &= (probe[centers[:, None] + np.arange(1, 6)] == probe[centers + 1, None]).all(1)
    return data | {"centers": centers, "train": centers[~held], "test": centers[held],
                   "train_episodes": unique[~selected], "test_episodes": unique[selected],
                   "probe_centers": centers[complete_probe], "train_probes": centers[complete_probe & ~held],
                   "test_probes": centers[complete_probe & held]}


def batch(data, indices, device="cpu"):
    indices = np.asarray(indices)
    past = indices[:, None] + np.array([-4, -2, 0])
    future = indices[:, None] + np.array([1, 5])
    current = data["match"][indices]
    target = data["match"][future].transpose(0, 2, 1, 3)
    reliable = target[..., 2] >= data["hi"][None, :, None]
    reliable &= ~data["query"][:, -1].astype(bool)[None, :, None]
    mask = np.isfinite(target)
    mask[..., (0, 1, 3)] &= reliable[..., None]
    values = {"visual": data["visual"][past], "match": data["match"][past], "query": data["query"],
              "past_pad": data["pad"][indices[:, None] + np.arange(-4, 1)],
              "future_pad": data["pad"][indices[:, None] + np.arange(1, 6)], "next_match": target, "mask": mask}
    return {k: torch.from_numpy(np.ascontiguousarray(v)).to(device) for k, v in values.items()}


class Learner:
    def __init__(self, model, lr=1e-3):
        self.model, self.lr = model, lr
        self.device = next(model.parameters()).device
        self.opt = torch.optim.Adam(model.parameters(), lr=lr)
        self.updates = 0
        self.geometry_migration = None

    def update(self, batch):
        data = {k: batch[k].to(self.device) for k in ("visual", "match", "query", "past_pad", "future_pad", "next_match")}
        if data["future_pad"].ndim == 3:
            data["future_pad"] = data["future_pad"].unsqueeze(1)
        if data["future_pad"].shape[1] != 1:
            raise ValueError("Training requires one actually executed pad sequence per observation")
        current = torch.nan_to_num(data["match"][:, -1].float())[:, :, None]
        target = data["next_match"].float() - current
        mask = batch.get("mask", torch.ones_like(target)).to(self.device).float() * torch.isfinite(target)
        fixed = data["query"][..., -1].bool()
        if fixed.ndim == 1:
            fixed = fixed[None].expand(len(target), -1)
        mask[..., (0, 1, 3)] *= (~fixed[:, :, None, None]).float()
        if not mask.sum():
            return {"n": 0, "updates": self.updates}
        target = torch.nan_to_num(target)
        prediction = self.model(*(data[k] for k in ("visual", "match", "query", "past_pad", "future_pad")))[:, 0]
        error = (prediction - target).square()
        loss = (error * mask).sum() / mask.sum()
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0, error_if_nonfinite=True)
        self.opt.step()
        self.updates += 1
        with torch.no_grad():
            per_horizon = (error * mask).sum((0, 1, 3)) / mask.sum((0, 1, 3)).clamp_min(1)
            baseline = (target.square() * mask).sum((0, 1, 3)) / mask.sum((0, 1, 3)).clamp_min(1)
        return {"n": len(target), "updates": self.updates, "loss": float(loss.detach()),
                "mse": per_horizon.tolist(), "persistence_mse": baseline.tolist(),
                "valid": mask.sum((0, 1, 3)).tolist(), "grad_norm": float(grad)}

    def state_dict(self):
        return {"model": self.model.state_dict(), "optimizer": self.opt.state_dict(),
                "updates": self.updates, "lr": self.lr, "horizons": [1, 5], "geometry_mask": "endpoint_score_ge_hi",
                "geometry_migration": self.geometry_migration}

    def load_state_dict(self, state):
        if state["lr"] != self.lr or state["horizons"] != [1, 5]:
            raise ValueError("Motor learner configuration differs from checkpoint")
        if state.get("geometry_mask") not in (None, "both_score_ge_hi", "endpoint_score_ge_hi"):
            raise ValueError("Unknown geometry mask in motor learner checkpoint")
        self.model.load_state_dict(state["model"])
        self.opt.load_state_dict(state["optimizer"])
        self.updates = state["updates"]
        self.geometry_migration = state.get("geometry_migration")
        if state.get("geometry_mask") != "endpoint_score_ge_hi":
            self.geometry_migration = {"from": state.get("geometry_mask", "both_score_ge_hi_minus_0.2"), "to": "endpoint_score_ge_hi", "updates": self.updates}
            print(json.dumps({"learner_migration": self.geometry_migration}), flush=True)


def reviews(path):
    latest = {}
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
                identity = tuple(row[name] for name in ("session", "env", "ep", "attempt", "semantic"))
                latest[identity] = row
            except (ValueError, KeyError, TypeError):
                continue
    return list(latest.values())


def credit(data, assessments, gamma=0.997):
    if "goal" not in data or "attempt" not in data or "goal_specs" not in data:
        return []
    specs = json.loads(str(data["goal_specs"]))
    groups = {}
    for row in assessments:
        try:
            key, outcome = str(row["semantic"]), row["outcome"]
            spans = row["spans"]
            if outcome == "failure" and row.get("recorded_outcome") == "episode":
                continue
            if outcome not in ("success", "failure") or not spans or key not in specs:
                continue
            session, env, ep, attempt = (int(row[name]) for name in ("session", "env", "ep", "attempt"))
            split = int.from_bytes(hashlib.blake2b(np.asarray([0, session, env, ep], dtype="<i8").tobytes(), digest_size=8).digest(), "little") % 5
            if split == 0:
                continue
            if row.get("endpoint_tick") is None and (outcome == "success" or len(spans) != 1):
                continue
            endpoint = int(row["endpoint_tick"]) if row.get("endpoint_tick") is not None else int(spans[0][1]) - 1
            active = [(int(lo), int(hi)) for lo, hi in spans if int(lo) < endpoint <= int(hi)]
            if not active:
                continue
            active = [(int(lo), min(int(hi), endpoint)) for lo, hi in spans if int(lo) < endpoint]
            episode = (data["session"] == session) & (data["env"] == env) & (data["ep"] == ep)
            end = np.flatnonzero(episode & (data["tick"] == endpoint))
            if len(end) != 1:
                continue
            acted = np.zeros(len(data["tick"]), bool)
            for lo, hi in active:
                acted |= (data["tick"] >= lo) & (data["tick"] < hi)
            indices = np.flatnonzero(episode & acted & (data["goal"] == key) & (data["attempt"] == attempt))
            indices = indices[(indices >= 4) & (indices + 1 < len(data["tick"]))]
            if not len(indices):
                continue
            windows = indices[:, None] + np.arange(-4, 2)
            good = data["valid"][windows].all(1) & (np.diff(data["tick"][windows], axis=1) == 1).all(1)
            for name in ("session", "env", "ep"):
                good &= (data[name][windows] == data[name][indices, None]).all(1)
            elapsed = np.diff(data["ns"][windows], axis=1)
            good &= ((elapsed >= 50_000_000) & (elapsed <= 150_000_000)).all(1)
            terminal = data["tick"][indices + 1] == endpoint
            following = np.minimum(indices + 2, len(data["tick"]) - 1)
            adjacent = (following == indices + 2) & data["valid"][following]
            adjacent &= (data["tick"][following] == data["tick"][indices] + 2)
            for name in ("session", "env", "ep"):
                adjacent &= data[name][following] == data[name][indices]
            next_elapsed = data["ns"][following] - data["ns"][indices + 1]
            adjacent &= (next_elapsed >= 50_000_000) & (next_elapsed <= 150_000_000)
            adjacent &= (data["goal"][indices + 1] == key) & (data["attempt"][indices + 1] == attempt)
            td_mask = (terminal | adjacent)[good]
            indices, terminal = indices[good], terminal[good]
            if not len(indices):
                continue
            group = groups.setdefault(key, {"semantic": key, "targets": specs[key]["targets"][:2], "indices": [], "terminal": [], "td_mask": [], "reward": [], "discount": [], "returns": [], "attempts": set()})
            group["indices"].extend(indices.tolist())
            group["terminal"].extend(terminal.tolist())
            group["td_mask"].extend(td_mask.tolist())
            group["reward"].extend((terminal * float(outcome == "success")).tolist())
            group["discount"].extend((gamma ** ((data["ns"][indices + 1] - data["ns"][indices]) / 100_000_000)).tolist())
            group["returns"].extend((float(outcome == "success") * gamma ** ((data["ns"][end[0]] - data["ns"][indices + 1]) / 100_000_000)).tolist())
            group["attempts"].add((session, env, ep, attempt, key))
        except (KeyError, TypeError, ValueError, IndexError):
            continue
    for group in groups.values():
        for name in ("indices", "terminal", "td_mask", "reward", "discount", "returns"):
            group[name] = np.asarray(group[name], dtype=np.int64 if name == "indices" else np.float32)
    return list(groups.values())


def credit_batch(data, group, choices, device="cpu"):
    indices = group["indices"][choices]
    values = {}
    for prefix, centre in (("", indices), ("next_", indices + 1)):
        past = centre[:, None] + np.array([-4, -2, 0])
        values.update({prefix + "visual": data["visual"][past], prefix + "match": data["match"][past],
                       prefix + "past_pad": data["pad"][centre[:, None] + np.arange(-4, 1)],
                       prefix + "context": data["context"][centre] if "context" in data else np.zeros((len(centre), 3), np.float32)})
    values.update(query=data["query"], action=data["pad"][indices + 1],
                  next_action=data["pad"][np.minimum(indices + 2, len(data["pad"]) - 1)])
    values.update({name: group[name][choices] for name in ("terminal", "td_mask", "reward", "discount", "returns")})
    result = {name: torch.from_numpy(np.ascontiguousarray(value)).to(device) for name, value in values.items()}
    result["targets"] = [list(data["names"]).index(name) for name in group["targets"] if name in data["names"]]
    result["semantic"] = group["semantic"]
    return result


class CreditLearner:
    def __init__(self, motor, lr=1e-3, gamma=0.997):
        self.motor, self.lr, self.gamma = motor, lr, gamma
        self.device = next(motor.parameters()).device
        self.critic = Critic(motor.factors, motor.hidden).to(self.device)
        self.target = Critic(motor.factors, motor.hidden).to(self.device)
        self.optimizers, self.counts, self.budget = {}, {}, {}
        self.updates = 0

    def ensure(self, key):
        if key not in self.optimizers:
            head = self.critic.ensure(key)
            self.target.ensure(key).load_state_dict(head.state_dict())
            self.optimizers[key] = torch.optim.Adam(head.parameters(), lr=self.lr)

    def update(self, values):
        key = values["semantic"]
        self.ensure(key)
        with torch.no_grad():
            features = []
            for prefix in ("", "next_"):
                state = self.motor.features(values[prefix + "visual"], values[prefix + "match"], values["query"], values[prefix + "past_pad"])
                pooled = state[:, values["targets"]].mean(1) if values["targets"] else state.mean(1) if state.shape[1] else state.new_zeros((len(state), self.motor.hidden))
                features.append(torch.cat([pooled, values[prefix + "context"].float()], -1))
            continuation = self.target(features[1], values["next_action"], key).clamp(0, 1)
            td = (values["reward"] + values["discount"] * (1 - values["terminal"]) * continuation).clamp(0, 1)
        predicted = self.critic(features[0], values["action"], key)
        target = torch.where(values["td_mask"].bool(), (td + values["returns"]) / 2, values["returns"])
        loss = F.smooth_l1_loss(predicted, target, beta=0.05)
        self.optimizers[key].zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.heads[key].parameters(), 1.0, error_if_nonfinite=True)
        self.optimizers[key].step()
        with torch.no_grad():
            for target, source in zip(self.target.heads[key].parameters(), self.critic.heads[key].parameters()):
                target.lerp_(source, 0.01)
        self.updates += 1
        return {"value_updates": self.updates, "semantic": key, "value_loss": float(loss.detach()),
                "q": float(predicted.detach().mean()), "td_target": float(td.mean()), "mc_target": float(values["returns"].mean()), "reviewed_attempts": self.counts.get(key, 0)}

    def state_dict(self):
        return {"model": self.critic.state_dict(), "target": self.target.state_dict(),
                "optimizer": {key: opt.state_dict() for key, opt in self.optimizers.items()},
                "updates": self.updates, "counts": self.counts, "budget": self.budget, "lr": self.lr, "gamma": self.gamma}

    def load_state_dict(self, state):
        if state["lr"] != self.lr or state["gamma"] != self.gamma:
            raise ValueError("Critic configuration differs from checkpoint")
        for key in state["optimizer"]:
            self.ensure(key)
        self.critic.load_state_dict(state["model"])
        self.target.load_state_dict(state["target"])
        for key, optimizer in state["optimizer"].items():
            self.optimizers[key].load_state_dict(optimizer)
        self.updates, self.counts, self.budget = state["updates"], state["counts"], state.get("budget", {})
