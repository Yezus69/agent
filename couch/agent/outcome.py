import collections
import copy
import json
import math
import os
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from couch.agent.motor import heat, onehot, tokmap


def append(path, row):
    with Path(path).open("a") as f:
        f.write(json.dumps(row, allow_nan=False) + "\n")


def atomic(path, obj):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def features(dyn, tok, prev, foot):
    f = torch.stack([foot[..., 0] / 160 - 1, foot[..., 1] / 120 - 1, foot[..., 2], foot[..., 3], foot[..., 4]], -1).flatten(1)
    x = torch.cat([tokmap(tok), heat(foot), torch.zeros(len(tok), 3, 15, 20, device=tok.device)], 1)
    return torch.cat([dyn.enc(x), F.gelu(dyn.prev(torch.cat([onehot(prev, dyn.factors).flatten(1), f], -1)))], -1)


def summaries(pix, sup, foot):
    return torch.cat([(pix[..., [4, 9, 19], :] - foot[:, None, None, :2]).flatten(2) / 100,
                      torch.stack([sup.mean(-1), sup.min(-1).values, sup[..., -5:].mean(-1)], -1)], -1)


class Value(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("centre", torch.zeros(901))
        self.register_buffer("scale", torch.ones(901))
        self.register_buffer("rate", torch.tensor(.5))
        self.linear = nn.Linear(901, 1)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x):
        return self.linear((x - self.centre) / self.scale)[..., 0]


class Selector(nn.Module):
    def __init__(self, factors):
        super().__init__()
        self.factors = list(factors)
        self.gru = nn.GRU(640 + sum(factors) + 1, 256, batch_first=True)
        self.text = nn.Sequential(nn.Linear(256, 128), nn.GELU())
        self.chunk = nn.Linear(20 * sum(factors), 64)
        self.roll = nn.Linear(9, 32)
        self.pick = nn.Sequential(nn.Linear(256 + 128 + 4 + 64 + 32, 256), nn.GELU(), nn.Linear(256, 1))
        self.keep = copy.deepcopy(self.pick)
        self.keep_context = nn.Linear(2, 1, bias=False)
        nn.init.zeros_(self.keep_context.weight)
        self.v = Value()
        self.predict = nn.Linear(256 + sum(factors), 640)
        for m in (self.pick[-1], self.keep[-1]):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def state(self, h, text, goal):
        return torch.cat([h, self.text(text), goal], -1)

    def candidate(self, chunks, summary):
        return torch.cat([F.gelu(self.chunk(onehot(chunks, self.factors).flatten(-2))), F.gelu(self.roll(summary))], -1)

    def distribution(self, h, text, goal, event):
        dev = h.device
        chunks = torch.as_tensor(event["chunks"], dtype=torch.long, device=dev)
        summary = torch.as_tensor(event["summary"], dtype=torch.float32, device=dev)
        z = self.state(h, text, goal)
        c = self.candidate(chunks, summary)
        z = torch.cat([z.expand(len(c), -1), c], -1)
        if event["kind"] == "pick":
            base = torch.as_tensor(event["base"], device=dev)
            return (base + self.pick(z)[:, 0]).double().log_softmax(-1)
        context = torch.as_tensor(event.get("keep_context", [0, 0]), dtype=torch.float32, device=dev)
        logit = (self.keep(z)[0, 0] + self.keep_context(context)[0] + float(event["base"])).double()
        return torch.stack([F.logsigmoid(-logit), F.logsigmoid(logit)])

    def value(self, x):
        return self.v(x.detach())


def sequence(net, data, dev):
    x = torch.as_tensor(data["x"], dtype=torch.float32, device=dev)
    h = torch.as_tensor(data["h0"], dtype=torch.float32, device=dev).view(1, 1, -1)
    hs = []
    for k in range(0, len(x), 150):
        o, h = net.gru(x[None, k:k + 150], h.detach())
        hs.append(o[0])
    return torch.cat(hs), torch.as_tensor(data["text"], dtype=torch.float32, device=dev), torch.as_tensor(data["goal"], dtype=torch.float32, device=dev)


def credit_events(data):
    ticks = collections.defaultdict(list)
    cuts = set()
    for s in data["segments"]:
        if s["events"] and s.get("why", "running") not in ("preempt", "running"):
            cuts.add(s["events"][-1]["tick"] + 1)
        for e in s["events"]:
            if (e.get("applied_frame_tick") if e.get("applied_frame_tick") is not None else e["tick"]) <= data.get("credit_end", math.inf):
                ticks[e["tick"]].append(e)
    window, last = [], None
    for tick, events in sorted(ticks.items()):
        owned = all(e["applied"] for e in events) and any(e.get("pad") is not None for e in events)
        if window and (not owned or tick in cuts or tick != last + 1 or tick - window[0]["tick"] >= 10):
            yield window
            window = []
        if owned:
            window.extend(sorted(events, key=lambda e: e["kind"] == "pick"))
            last = tick
    if window:
        yield window


def value_inputs(data):
    ats = [ev[0]["at"] for ev in credit_events(data)]
    elapsed = np.array([(at - data["start_at"]) / 10 for at in ats], np.float32)
    return np.concatenate([data["x"][ats, :640], data["text"][ats], data["goal"][ats], elapsed[:, None]], -1).astype(np.float32)


def attempt_logps(net, data, dev):
    hs, text, goal = sequence(net, data, dev)
    belief = torch.as_tensor(data["belief"], dtype=torch.float32, device=dev)
    logs, old, kl = [], [], []
    for ev in credit_events(data):
        a, b, ks = [], [], []
        for e in ev:
            j = e["at"]
            p = net.distribution(belief[j], text[j], goal[j], e)
            q = torch.as_tensor(e["log_all"], dtype=p.dtype, device=dev)
            a.append(p[e["chosen"]])
            b.append(float(e["logp"]))
            ks.append((p.exp() * (p - q)).sum())
        logs.append(torch.stack(a).sum())
        old.append(sum(b))
        kl.append(torch.stack(ks).sum())
    v = net.value(torch.as_tensor(value_inputs(data), device=dev))
    following = torch.as_tensor(data["x"][1:], dtype=torch.float32, device=dev)
    pred = F.smooth_l1_loss(net.predict(torch.cat([hs[:-1], following[:, 640:640 + sum(net.factors)]], -1)), following[:, :640]) if len(hs) > 1 else hs.sum() * 0
    return logs, old, kl, v, pred


class Paired:
    def __init__(self, nets, dev, seed=0):
        self.dev = torch.device(dev)
        self.nets = {k: copy.deepcopy(v).to(self.dev).train() for k, v in nets.items()}
        self.opt = {k: torch.optim.Adam([p for n, p in v.named_parameters() if not n.startswith("v.")], lr=1e-3) for k, v in self.nets.items()}
        self.vopt = {k: torch.optim.Adam(v.v.parameters(), lr=3e-3) for k, v in self.nets.items()}
        self.replay = {k: collections.deque(maxlen=32768) for k in self.nets}
        self.value_seen = set()
        self.rng = np.random.default_rng(seed)
        self.updates = 0
        self.actor_updates = 0
        self.value_updates = 0
        self.last = {}

    def prepare(self, batches):
        for arm, batch in batches.items():
            for d in batch:
                x = value_inputs(d)
                with torch.no_grad():
                    d["baseline"] = self.nets[arm].value(torch.as_tensor(x, device=self.dev)).sigmoid().cpu().numpy()
                d["constant_baseline"] = float(self.nets[arm].v.rate)
                d["prepared_at"] = self.updates
                key = arm, d["attempt_id"]
                if key not in self.value_seen:
                    self.value_seen.add(key)
                    self.replay[arm].extend((r.copy(), float(d["reward"])) for r in x)

    def loss(self, arm, batch, shift_override=None, allow_actor=True):
        net = self.nets[arm]
        rows = [attempt_logps(net, d, self.dev) for d in batch]
        reward = torch.tensor([d["reward"] for d in batch], device=self.dev)
        mixed = bool(reward.min() != reward.max())
        shift = 0
        actor_reward = reward
        if arm == "P" and mixed and allow_actor:
            shift = int(self.rng.integers(1, len(batch))) if shift_override is None else int(shift_override)
            actor_reward = torch.roll(reward, shift)
        adv = [actor_reward[i] - torch.as_tensor(d["baseline"], device=self.dev) for i, d in enumerate(batch)]
        centre = torch.stack([a.mean() for a in adv]).mean()
        scale = torch.stack([(a - centre).square().mean() for a in adv]).mean().sqrt().clamp_min(.1)
        adv = [(a - centre) / scale if mixed and allow_actor else torch.zeros_like(a) for a in adv]
        pol, ks, pred, movement = [], [], [], []
        for i, (logs, old, kl, v, pr) in enumerate(rows):
            lp = torch.stack(logs)
            mu = torch.tensor(old, dtype=lp.dtype, device=self.dev)
            ratio = (lp - mu).clamp(-20, 20).exp()
            pol.append(-torch.minimum(ratio * adv[i], ratio.clamp(.8, 1.2) * adv[i]).mean())
            ks.append(torch.stack(kl).sum() / sum(len(ev) for ev in credit_events(batch[i])))
            movement.append((lp.detach() - mu).abs().mean())
            pred.append(pr)
        zero = rows[0][3].sum() * 0
        actor, kl = torch.stack(pol).mean(), torch.stack(ks).mean()
        if not mixed or not allow_actor:
            actor, kl = zero, zero
        prediction = torch.stack(pred).mean()
        values = torch.cat([torch.as_tensor(d["baseline"], device=self.dev) for d in batch])
        targets = torch.cat([torch.full_like(a, reward[i]) for i, a in enumerate(adv)])
        value = F.binary_cross_entropy(values.clamp(1e-6, 1 - 1e-6), targets)
        constant = torch.cat([torch.full_like(a, d["constant_baseline"]) for a, d in zip(adv, batch)])
        constant_loss = F.binary_cross_entropy(constant.clamp(1e-6, 1 - 1e-6), targets)
        loss = actor + .01 * kl + .1 * prediction
        evs = [ev for d in batch for ev in credit_events(d)]
        lengths = [len({e["tick"] for e in ev}) for ev in evs]
        factors = [len(ev) for ev in evs]
        actual = [s for d in batch for s in d["segments"] if any(e["applied"] and e.get("pad") is not None for e in s["events"])]
        av = torch.cat(adv)
        keeps = [e for ev in evs for e in ev if e["kind"] == "continue"]
        picks = [e for ev in evs for e in ev if e["kind"] == "pick"]
        stops = [e for e in keeps if not e["chosen"]]
        stats = {"attempts": len(batch), "windows": len(evs), "windows_per_attempt": len(evs) / len(batch),
                 "mean_window_ticks": float(np.mean(lengths)), "mean_window_factors": float(np.mean(factors)),
                 "segments": len(actual), "segments_per_attempt": len(actual) / len(batch),
                 "mean_applied_segment_ticks": float(np.mean([sum(e["applied"] and e.get("pad") is not None for e in s["events"]) for s in actual])),
                 "actor": float(actor.detach()), "value": float(value), "prediction": float(prediction.detach()), "kl": float(kl.detach()),
                 "constant_value": float(constant_loss), "value_prequential": all(d["prepared_at"] == self.updates for d in batch),
                 "adv_mean": float(torch.stack([a.mean() for a in adv]).mean()), "adv_min": float(av.min()), "adv_max": float(av.max()),
                 "mixed": mixed, "actor_enabled": bool(mixed and allow_actor), "shuffle_shift": shift,
                 "shuffle_return_changed": float((actor_reward != reward).float().mean()),
                 "continue_events": len(keeps), "mean_behavior_keep_probability": float(np.mean([np.exp(e["log_all"][1]) for e in keeps])) if keeps else 0.,
                 "mean_behavior_native_pick_probability": float(np.mean([np.exp(e["log_all"][0]) for e in picks])) if picks else 0.,
                 "stops_agree_native_share": float(np.mean([not e.get("native_keep", e["base"] > 0) for e in stops])) if stops else 0.,
                 "logp_change_before": float(torch.stack(movement).mean())}
        stats["attempt_ids"] = [d["attempt_id"] for d in batch]
        stats["credit_from"] = [batch[(i - shift) % len(batch)]["attempt_id"] for i in range(len(batch))]
        stats["actor_returns"] = actor_reward.cpu().tolist()
        stats["truthful_returns"] = reward.cpu().tolist()
        stats["advantages"] = [a.detach().cpu().tolist() for a in adv]
        return loss, stats

    def fit_value(self):
        stats = {}
        for arm in ("L", "P"):
            model = self.nets[arm].v
            replay = list(self.replay[arm])
            model.rate.fill_(sum(y for x, y in replay) / len(replay))
            losses = []
            for _ in range(4):
                ids = self.rng.integers(len(replay), size=256)
                x = torch.as_tensor(np.stack([replay[i][0] for i in ids]), device=self.dev)
                y = torch.tensor([replay[i][1] for i in ids], device=self.dev)
                self.vopt[arm].zero_grad(set_to_none=True)
                loss = F.binary_cross_entropy_with_logits(model(x), y)
                (loss + .3 * model.linear.weight.square().sum()).backward()
                nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
                self.vopt[arm].step()
                losses.append(float(loss.detach()))
            stats[arm] = {"value_replay_bce": float(np.mean(losses)), "value_replay_windows": len(replay)}
        self.value_updates += 4
        return stats

    def step(self, batches):
        if any("baseline" not in d for b in batches.values() for d in b):
            self.prepare(batches)
        before = {}
        allow_actor = all(len({d["reward"] for d in b}) > 1 for b in batches.values())
        for arm in ("L", "P"):
            self.opt[arm].zero_grad(set_to_none=True)
            loss, before[arm] = self.loss(arm, batches[arm], allow_actor=allow_actor)
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite paired loss")
            loss.backward()
            norm = nn.utils.clip_grad_norm_([p for n, p in self.nets[arm].named_parameters() if not n.startswith("v.")], 10, error_if_nonfinite=True)
            before[arm]["grad_norm"] = float(norm)
        for arm in ("L", "P"):
            self.opt[arm].step()
        self.updates += 1
        self.actor_updates += int(allow_actor)
        for arm in ("L", "P"):
            with torch.no_grad():
                _, after = self.loss(arm, batches[arm], shift_override=before[arm]["shuffle_shift"], allow_actor=allow_actor)
            before[arm]["logp_change_after"] = after["logp_change_before"]
            before[arm]["actor_after"] = after["actor"]
            before[arm]["kl_after"] = after["kl"]
            before[arm]["updates"] = self.updates
            before[arm]["actor_updates"] = self.actor_updates
        value = self.fit_value()
        for arm in ("L", "P"):
            before[arm].update(value[arm], value_updates=self.value_updates)
        self.last = before
        return before

    def state(self):
        return {"nets": {k: {n: t.detach().cpu().clone() for n, t in v.state_dict().items()} for k, v in self.nets.items()},
                "opt": {k: v.state_dict() for k, v in self.opt.items()}, "vopt": {k: v.state_dict() for k, v in self.vopt.items()},
                "replay": self.replay, "value_seen": self.value_seen, "value_updates": self.value_updates,
                "rng": copy.deepcopy(self.rng.bit_generator.state), "updates": self.updates, "actor_updates": self.actor_updates, "last": self.last}

    def load(self, state):
        for k in self.nets:
            self.nets[k].load_state_dict(state["nets"][k])
            self.opt[k].load_state_dict(state["opt"][k])
            self.vopt[k].load_state_dict(state["vopt"][k])
        for key in ("replay", "value_seen", "value_updates"):
            setattr(self, key, state[key])
        self.rng.bit_generator.state = state["rng"]
        self.updates, self.last = state["updates"], state["last"]
        self.actor_updates = state["actor_updates"]


class Worker(threading.Thread):
    def __init__(self, root, nets, dev, seed, train=True, verifier_version=None):
        super().__init__(daemon=True)
        self.root, self.train = Path(root), train
        self.learner = Paired(nets, dev, seed)
        self.lock = threading.RLock()
        self.offset, self.seen = 0, set()
        self.verifier_version = verifier_version
        self.waiting, self.batches = [], {"L": [], "P": []}
        self.texts, self.requested, self.words = {}, set(), None
        self.publication, self.stop, self.error = None, False, None

    def poll(self):
        f = self.root / "verdicts.jsonl"
        if f.exists():
            with f.open() as inp:
                inp.seek(self.offset)
                while line := inp.readline():
                    if not line.endswith("\n"):
                        break
                    v = json.loads(line)
                    self.offset = inp.tell()
                    key = int(v["attempt_id"])
                    if key in self.seen:
                        continue
                    self.seen.add(key)
                    if v.get("source") != "visual":
                        raise ValueError("outcome learning accepts visual verdicts only")
                    version = v.get("verifier_version")
                    if not isinstance(version, str) or not version:
                        raise ValueError("visual verdict must identify its verifier version")
                    if self.verifier_version is not None and self.verifier_version != version:
                        raise ValueError("verifier changed within an outcome experiment")
                    self.verifier_version = version
                    if v["out"] not in ("achieved", "failed") or v.get("continuity") not in ("continuous", "task_transition"):
                        continue
                    self.waiting.append(v)
        left = []
        for v in self.waiting:
            p = self.root / "data" / f"{v['attempt_id']:09d}.pt"
            if not p.exists():
                left.append(v)
                continue
            d = torch.load(p, map_location="cpu", weights_only=False)
            if d.get("format") != 3 or any((e["kind"] == "continue" and (float(e["base"]) != 0 or "keep_context" not in e)) or (e["applied"] and not isinstance(e.get("applied_frame_tick"), int)) for s in d["segments"] for e in s["events"]):
                raise ValueError("actor replay requires run-2 payloads with neutral continuation")
            if d["arm"] not in self.batches or not d["segments"]:
                continue
            if min((e["version"] for s in d["segments"] for e in s["events"]), default=-1) < self.learner.actor_updates - 16:
                append(self.root / "updates.jsonl", {"stale": d["attempt_id"], "updates": self.learner.updates})
                continue
            if v["out"] == "achieved":
                iv = v.get("interval")
                if not isinstance(iv, list) or len(iv) != 2 or any(not isinstance(k, int) for k in iv) or not d["start"] < iv[1] <= d["end"] + 20 or not d["start"] <= iv[0] <= iv[1]:
                    continue
                d["credit_end"] = iv[1]
            d["reward"] = float(v["out"] == "achieved")
            if not any(True for _ in credit_events(d)):
                continue
            self.batches[d["arm"]].append(d)
        self.waiting = left

    def run(self):
        try:
            while not self.stop:
                with self.lock:
                    todo = sorted(self.requested - self.texts.keys())
                if todo:
                    if self.words is None:
                        from couch.agent.words import Words
                        self.words = Words(str(self.learner.dev))
                    vec = self.words.embed(todo).float().cpu().numpy()
                    with self.lock:
                        self.texts.update(zip(todo, vec))
                with self.lock:
                    if self.train:
                        self.poll()
                        for arm, pending in self.batches.items():
                            fresh = [d for d in pending if min(e["version"] for s in d["segments"] for e in s["events"]) >= self.learner.actor_updates - 16]
                            keep = fresh[-64:]
                            kept = {d["attempt_id"] for d in keep}
                            dropped = [d["attempt_id"] for d in pending if d["attempt_id"] not in kept]
                            if dropped:
                                append(self.root / "updates.jsonl", {"expired_replay": dropped, "arm": arm, "actor_version": self.learner.actor_updates})
                            self.batches[arm] = keep
                        if min(map(len, self.batches.values())) >= 16:
                            batches = {k: self.batches[k][:16] for k in self.batches}
                            for k in self.batches:
                                del self.batches[k][:16]
                            for _ in range(2):
                                stats = self.learner.step(batches)
                                append(self.root / "updates.jsonl", stats)
                            self.publication = self.learner.state()["nets"], self.learner.actor_updates
                time.sleep(.05)
        except BaseException:
            self.error = traceback.format_exc()
            append(self.root / "errors.jsonl", {"error": self.error})

    def state(self):
        return {"learner": self.learner.state(), "offset": self.offset, "seen": self.seen, "verifier_version": self.verifier_version, "waiting": self.waiting, "batches": self.batches,
                "texts": self.texts, "requested": self.requested, "publication": self.publication}

    def load(self, state):
        if self.verifier_version is not None and state["verifier_version"] is not None and self.verifier_version != state["verifier_version"]:
            raise ValueError("resume verifier_version differs from the frozen profile")
        self.learner.load(state["learner"])
        for k in ("offset", "seen", "waiting", "batches", "texts", "requested", "publication", "verifier_version"):
            setattr(self, k, state[k])


class Outcome:
    def __init__(self, run, factors, n, device, seed, config):
        self.root, self.dev, self.factors = Path(run) / "outcome", torch.device(device), list(factors)
        self.root.mkdir(parents=True, exist_ok=True)
        for d in ("data", "clips"):
            (self.root / d).mkdir(exist_ok=True)
        self.config = dict(config)
        if config["mode"] not in ("train", "frozen"):
            raise ValueError("outcome mode must be train or frozen")
        self.arms = config["arms"]
        if len(self.arms) != n or set(self.arms) - {"L", "P", "F0"}:
            raise ValueError("one L/P/F0 arm per body is required")
        self.train = config["mode"] == "train"
        if self.train and (not isinstance(config.get("verifier_version"), str) or not config["verifier_version"]):
            raise ValueError("training requires the exact frozen verifier_version in its profile")
        if self.train and (self.arms.count("L") != self.arms.count("P") or "F0" in self.arms):
            raise ValueError("paired training needs equal L/P bodies")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            base = Selector(factors)
        self.nets = {k: copy.deepcopy(base).to(self.dev).eval() for k in ("L", "P")}
        self.worker = Worker(self.root, self.nets, config["learner_device"], seed + 71, self.train, config.get("verifier_version"))
        self.version, self.next_id, self.tick = 0, 0, -1
        self.hidden = torch.zeros(1, n, 256, device=self.dev)
        self.history = [collections.deque(maxlen=150) for _ in range(n)]
        self.frame_history = [collections.deque(maxlen=31) for _ in range(n)]
        self.last_capture = np.zeros(n, np.int64)
        self.current, self.active, self.closed = [None] * n, [None] * n, []
        self.proposed, self.dispatch = [None] * n, [None] * n
        self.inflight = [[] for _ in range(n)]
        self.rng = [np.random.default_rng(seed + 97 + i) for i in range(n)]
        self.plan = None
        self.last_stats = {"segments": 0, "applied_ticks": 0, "rejected_ticks": 0, "attempts": 0}
        self.saved_sampler = None
        self.saver = ThreadPoolExecutor(1)
        self.saving = None
        self.writes = []
        own = self.root / "checkpoint.pt"
        load = own if own.exists() else config.get("load")
        if load is not None and not Path(load).exists():
            raise FileNotFoundError(load)
        if load is not None:
            self.load(torch.load(load, map_location="cpu", weights_only=False), Path(load) != own)
        archived = [int(p.stem) for p in (self.root / "data").glob("*.pt")]
        self.next_id = max(self.next_id, max(archived, default=-1) + 1)

    def bind(self, plan, dyn):
        self.plan = plan
        plan.dyn, plan.outcome = dyn, self
        if self.saved_sampler is not None:
            s = self.saved_sampler
            plan.best = s["best"]
            plan.chunks.rng.bit_generator.state = s["rng"]
            plan.chunks.cur, plan.chunks.pos = s["cur"], s["pos"]
            for key, value in s["gen"].items():
                gen = torch.Generator(self.dev)
                gen.set_state(value)
                plan.chunks.gen[torch.device(key)] = gen

    def start(self):
        self.worker.start()

    def publish(self):
        if self.worker.error:
            raise RuntimeError(self.worker.error)
        for future in self.writes:
            if future.done():
                future.result()
        self.writes = [f for f in self.writes if not f.done()]
        if self.worker.lock.acquire(blocking=False):
            try:
                if self.worker.publication is not None:
                    sd, self.version = self.worker.publication
                    for k, net in self.nets.items():
                        net.load_state_dict(sd[k])
                    self.worker.publication = None
            finally:
                self.worker.lock.release()

    def end_segment(self, i, why):
        seg = self.active[i]
        if seg is not None:
            seg["why"] = why
            self.active[i] = None

    def boundary(self, i, tick, why, intent=None, expect=""):
        self.end_segment(i, why)
        a = self.current[i]
        if a is not None:
            a["end"], a["why"] = tick, why
            self.closed.append(a)
            self.current[i] = None
        if intent is not None:
            context = list(self.history[i])
            self.current[i] = {"format": 3, "attempt_id": self.next_id, "env": i, "arm": self.arms[i], "intent": intent, "expect": expect,
                               "start": tick, "end": tick, "why": "running", "segments": [], "observations": context,
                               "start_at": len(context), "frames": [], "before_frame": self.frame_history[i][0] if self.frame_history[i] else None,
                               "h0": context[0]["before"] if context else self.hidden[0, i].cpu().numpy().copy()}
            self.next_id += 1

    @torch.no_grad()
    def observe(self, tick, jpgs, intents, expects, reset, cut, tok, prev, foot, capture_ns=None):
        self.tick = tick
        self.publish()
        captures = np.full(len(intents), time.perf_counter_ns(), np.int64) if capture_ns is None else capture_ns
        dt = np.where((self.last_capture > 0) & ~reset, np.clip((captures - self.last_capture) / 1e9, 0, 2), .1).astype(np.float32)
        self.last_capture = captures.copy()
        x = torch.cat([features(self.plan.dyn, tok, prev, foot), onehot(prev[:, -1], self.factors), torch.as_tensor(dt, device=self.dev)[:, None]], -1)
        x = x.half().float()
        for i, intent in enumerate(intents):
            if reset[i]:
                self.boundary(i, tick, "reset")
                self.history[i].clear()
                self.frame_history[i].clear()
                self.hidden[:, i] = 0
                self.plan.best[i] = None
            elif cut[i]:
                self.end_segment(i, "view_change")
            old = self.current[i]
            if (old["intent"] if old else None) != intent:
                self.boundary(i, tick, "replaced", intent, expects[i])
            expectation = self.current[i]["expect"] if self.current[i] is not None else expects[i]
            key = (intent or "") + "\n" + expectation
            self.worker.requested.add(key)
            text = self.worker.texts.get(key, np.zeros(256, np.float32)).copy()
            before = self.hidden[0, i].cpu().numpy().copy()
            if self.arms[i] in self.nets:
                self.hidden[:, i:i + 1] = self.nets[self.arms[i]].gru(x[i:i + 1, None], self.hidden[:, i:i + 1])[1]
            obs = {"tick": tick, "x": x[i].cpu().numpy().copy(), "before": before, "belief": self.hidden[0, i].cpu().numpy().copy(), "text": text, "goal": np.zeros(4, np.float32)}
            self.history[i].append(obs)
            self.frame_history[i].append((tick, int(captures[i]), jpgs[i]))
            if self.current[i] is not None:
                self.current[i]["observations"].append(obs)
                self.current[i]["frames"].append((tick, int(captures[i]), jpgs[i]))
        for a in self.closed:
            a["frames"].append((tick, int(captures[a["env"]]), jpgs[a["env"]]))
        self.flush(tick)

    @torch.no_grad()
    def choose(self, idx, futs, cost, pix, sup, foot, goals):
        chosen = cost.argmin(-1).clone()
        for j, i in enumerate(idx):
            if self.arms[i] == "F0" or self.current[i] is None:
                self.end_segment(i, "unowned")
                continue
            net, a = self.nets[self.arms[i]], self.current[i]
            at = len(a["observations"]) - 1
            o = a["observations"][at]
            g = torch.cat([(goals[j] - foot[j, :2]) / torch.tensor([160, 120], device=self.dev), goals[j] / torch.tensor([160, 120], device=self.dev) - 1])
            o["goal"] = g.cpu().numpy().copy()
            t = torch.as_tensor(o["text"], device=self.dev)
            h = self.hidden[0, i]
            native = int(chosen[j])
            carry = futs.shape[1] - 1
            summary = summaries(pix[j:j + 1], sup[j:j + 1], foot[j:j + 1])[0]
            events = []
            preempted = False
            if self.active[i] is not None and self.plan.best[i] is not None:
                age = (self.tick - self.active[i]["events"][0]["tick"]) / 10
                margin = float((cost[j, carry] - cost[j, :-1].min()).clamp(-1000, 1000)) / 100
                e = {"kind": "continue", "at": at, "tick": self.tick, "chunks": futs[j, -1:].cpu().numpy().astype(np.int8),
                     "summary": summary[-1:].cpu().numpy(), "base": 0., "keep_context": [margin, age], "native_keep": native == carry, "version": self.version, "applied": False}
                lp = net.distribution(h, t, g, e).cpu().numpy()
                prob = np.exp(lp)
                prob /= prob.sum()
                lp = np.log(prob)
                keep = int(self.rng[i].choice(2, p=prob))
                e.update(chosen=keep, logp=float(lp[keep]), log_all=lp, pad=None)
                self.active[i]["events"].append(e)
                events.append(e)
                if keep:
                    chosen[j] = carry
                else:
                    self.end_segment(i, "preempt")
                    preempted = True
            if self.active[i] is None:
                if preempted:
                    native = int(cost[j, :-1].argmin())
                top = cost[j].argsort()[:64].cpu().numpy()
                raw = self.rng[i].choice(futs.shape[1] - 1, min(64, futs.shape[1] - 1), replace=False)
                ids = list(dict.fromkeys([native, *top.tolist(), *raw.tolist(), carry]))
                ids = np.array([k for k in ids if not preempted or k != carry], np.int64)
                base = np.full(len(ids), .1 / len(ids), np.float32)
                base[0] += .9
                e = {"kind": "pick", "at": at, "tick": self.tick, "chunks": futs[j, ids].cpu().numpy().astype(np.int8),
                     "summary": summary[ids].cpu().numpy(), "base": np.log(base), "version": self.version, "applied": False, "candidate_indices": ids}
                lp = net.distribution(h, t, g, e).cpu().numpy()
                prob = np.exp(lp)
                prob /= prob.sum()
                lp = np.log(prob)
                pick = int(self.rng[i].choice(len(ids), p=prob))
                e.update(chosen=pick, logp=float(lp[pick]), log_all=lp, pad=None)
                chosen[j] = int(ids[pick])
                seg = {"events": [e], "valid": True, "why": "running"}
                a["segments"].append(seg)
                self.active[i] = seg
                events.append(e)
                self.last_stats["segments"] += 1
            self.proposed[i] = {"events": events, "segment": self.active[i], "pad": futs[j, chosen[j], 0].cpu().numpy().copy(), "tick": self.tick}
        return chosen

    def commit(self, pads, eligible):
        for i, p in enumerate(self.proposed):
            if p is None:
                if not eligible[i]:
                    self.end_segment(i, "idle_or_program")
                continue
            ok = bool(eligible[i] and np.array_equal(p["pad"], pads[i]))
            if not ok:
                p["segment"]["valid"] = False
                self.end_segment(i, "override")
            for e in p["events"]:
                if e["kind"] == "pick" or e["chosen"]:
                    e["pad"] = p["pad"].astype(np.int8)
                e["applied"] = False
            self.dispatch[i] = p if ok else None
        self.proposed = [None] * len(self.arms)

    def submitted(self, pads, late, sequences=None):
        for i, p in enumerate(self.dispatch):
            if p is None:
                continue
            ok = not late[i] and np.array_equal(p["pad"], pads[i])
            if not ok:
                p["segment"]["valid"] = False
                for e in p["events"]:
                    e["applied"] = False
                self.end_segment(i, "late_or_unsubmitted")
                self.last_stats["rejected_ticks"] += 1
            elif sequences is None:
                for e in p["events"]:
                    e["applied"] = True
                    e["applied_frame_tick"] = self.tick + 1
                self.last_stats["applied_ticks"] += 1
            else:
                self.inflight[i].append((int(sequences[i]), p))
            append(self.root / "submitted.jsonl", {"env": i, "decision_tick": p["tick"], "submitted_tick": self.tick + 1, "accepted": bool(ok), "sequence": int(sequences[i]) if sequences is not None else None, "pad": p["pad"].astype(int).tolist()})
        self.dispatch = [None] * len(self.arms)

    def confirm(self, sequences, pads):
        for i in range(len(self.arms)):
            left = []
            for seq, p in self.inflight[i]:
                if seq > sequences[i]:
                    left.append((seq, p))
                    continue
                ok = bool(seq == sequences[i] and np.array_equal(p["pad"], pads[i]))
                for e in p["events"]:
                    e["applied"] = ok
                    e["applied_frame_tick"] = self.tick + 1 if ok else None
                if not ok:
                    p["segment"]["valid"] = False
                    self.end_segment(i, "unobserved_application")
                self.last_stats["applied_ticks" if ok else "rejected_ticks"] += 1
                append(self.root / "applied.jsonl", {"env": i, "decision_tick": p["tick"], "observed_frame_tick": self.tick + 1, "sequence": seq, "observed_sequence": int(sequences[i]), "applied": ok})
            self.inflight[i] = left

    def flush(self, tick, force=False):
        left = []
        for a in self.closed:
            if not force and tick < a["end"] + 20:
                left.append(a)
                continue
            obs = a.pop("observations")
            frames = a.pop("frames")
            before = a.pop("before_frame")
            if not obs or not frames:
                continue
            wanted = np.linspace(a["start"], min(a["end"] + 20, frames[-1][0]), 12)
            selected = [min(frames, key=lambda r: abs(r[0] - t)) for t in wanted]
            reference_ns = selected[0][1]
            selected = [before or selected[0]] + selected
            ticks = np.array([f[0] for f in selected], np.int64)
            seconds = (np.array([f[1] for f in selected], np.int64) - reference_ns) / 1e9
            jpg = [f[2] for f in selected]
            clip = self.root / "clips" / f"{a['attempt_id']:09d}.npz"
            data = a | {"x": np.stack([o["x"] for o in obs]), "belief": np.stack([o["belief"] for o in obs]), "text": np.stack([o["text"] for o in obs]), "goal": np.stack([o["goal"] for o in obs])}
            data["windows"] = [{"start": ev[0]["tick"], "end": ev[-1]["tick"], "log_mu": sum(e["logp"] for e in ev),
                                "factors": [(e["tick"], e["kind"]) for e in ev], "applied_ticks": len({e["tick"] for e in ev})} for ev in credit_events(data)]
            for s in data["segments"]:
                s["log_mu"] = sum(e["logp"] for e in s["events"])
                s["applied_ticks"] = sum(e["applied"] and e.get("pad") is not None for e in s["events"])
                s["start"] = s["events"][0]["tick"]
                s["end"] = s["events"][-1]["tick"]
            meta = {k: v for k, v in a.items() if k not in ("segments", "h0")}
            meta |= {"clip": str(clip.resolve()), "data": str((self.root / "data" / f"{a['attempt_id']:09d}.pt").resolve()), "segments": len(a["segments"]), "ticks": ticks.tolist()}
            self.writes.append(self.saver.submit(self.write_attempt, clip, ticks, seconds, jpg, before, data, meta))
            self.last_stats["attempts"] += 1
        self.closed = left

    def write_attempt(self, clip, ticks, seconds, jpg, before, data, meta):
        prior = before or (int(ticks[0]), 0, jpg[0])
        np.savez_compressed(clip, tick=ticks, seconds=seconds, jpg=np.frombuffer(b"".join(jpg), np.uint8), off=np.cumsum([0] + [len(j) for j in jpg]),
                            before_tick=np.array(prior[0]), before_jpg=np.frombuffer(prior[2], np.uint8), has_before=np.array(before is not None))
        atomic(meta["data"], data)
        append(self.root / "attempts.jsonl", meta)

    def snapshot(self):
        sampler = None
        if self.plan is not None:
            c = self.plan.chunks
            sampler = {"best": self.plan.best, "rng": c.rng.bit_generator.state, "cur": c.cur, "pos": c.pos, "gen": {str(k): v.get_state() for k, v in c.gen.items()}}
        with self.worker.lock:
            return {"format": 3, "mode": self.config["mode"], "actors": {k: {n: t.detach().cpu().clone() for n, t in net.state_dict().items()} for k, net in self.nets.items()}, "worker": self.worker.state(),
                    "hidden": self.hidden.cpu().clone(), "rng": [r.bit_generator.state for r in self.rng], "last_capture": self.last_capture, "version": self.version, "next_id": self.next_id, "tick": self.tick,
                    "history": self.history, "frame_history": self.frame_history, "current": self.current, "active": self.active, "closed": self.closed, "proposed": self.proposed, "dispatch": self.dispatch, "inflight": self.inflight,
                    "stats": self.last_stats, "sampler": sampler, "arms": self.arms}

    def load(self, state, transfer=False):
        if state.get("format") != 3:
            raise ValueError("run-1 state needs the explicit build3/migrate.py migration")
        if (not transfer and state.get("mode", self.config["mode"]) != self.config["mode"]) or (transfer and self.train and state.get("mode") == "frozen"):
            raise ValueError("a frozen audit/evaluation checkpoint cannot become a training checkpoint")
        for k in self.nets:
            self.nets[k].load_state_dict(state["actors"][k])
        self.version = state["version"]
        if transfer:
            self.worker.texts = copy.deepcopy(state["worker"]["texts"])
            if self.train:
                contract = state["worker"].get("verifier_version")
                if contract is not None and contract != self.worker.verifier_version:
                    raise ValueError("a changed reward contract requires an explicit migration")
                self.worker.learner.load(state["worker"]["learner"])
                self.next_id = state.get("next_id", max((k[1] for k in self.worker.learner.value_seen), default=-1) + 1)
            return
        if self.arms != state["arms"]:
            raise ValueError("resume arm assignment changed")
        self.worker.load(state["worker"])
        self.hidden = state["hidden"].to(self.dev)
        for r, s in zip(self.rng, state["rng"]):
            r.bit_generator.state = s
        for k in ("next_id", "tick", "last_capture", "history", "frame_history", "current", "active", "closed", "proposed", "dispatch", "inflight"):
            setattr(self, k, state[k])
        self.last_stats, self.saved_sampler = state["stats"], state["sampler"]

    def save(self, block=False):
        if self.saving is not None and self.saving.done():
            self.saving.result()
        if self.saving is not None and not self.saving.done() and not block:
            return
        if not self.worker.lock.acquire(blocking=block):
            return
        try:
            state = copy.deepcopy(self.snapshot())
        finally:
            self.worker.lock.release()
        self.saving = self.saver.submit(atomic, self.root / "checkpoint.pt", state)
        if block:
            self.saving.result()

    def stats(self):
        if self.worker.error:
            raise RuntimeError(self.worker.error)
        out = {"outcome_" + k: v for k, v in self.last_stats.items()}
        out |= {"outcome_updates": self.worker.learner.updates, "outcome_actor_version": self.version, "outcome_queue_L": len(self.worker.batches["L"]), "outcome_queue_P": len(self.worker.batches["P"])}
        out["outcome_learner"] = self.worker.learner.last
        return out

    def close(self):
        self.worker.stop = True
        if self.worker.ident is not None:
            self.worker.join()
        if not self.worker.error:
            self.publish()
        self.submitted(np.zeros((len(self.arms), len(self.factors)), np.int64), np.ones(len(self.arms), bool))
        for i in range(len(self.arms)):
            self.boundary(i, self.tick, "run_end")
        self.flush(self.tick, True)
        self.save(True)
        self.saver.shutdown()
        for future in self.writes:
            future.result()
        if self.worker.error:
            raise RuntimeError(self.worker.error)
