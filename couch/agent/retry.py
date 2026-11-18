import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from couch.agent.one import GRID, K, NA, NB, STICK


def basis(net, span):
    from couch.agent.steer_goal import screen_basis
    digest = hashlib.sha256(f"{span}:{screen_basis(net)}".encode())
    for name, tensor in net.named_buffers():
        if name.startswith("steer_grid_"):
            digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def load_trials(paths, net, span):
    key = basis(net, span)
    rows, recordings = [], []
    fields = ("h", "original_pad", "detour_pad", "before", "after", "body", "randomized", "delivered", "completed")
    receipt = hashlib.sha256()
    groups = {}
    for path in dict.fromkeys(p.resolve() for p in paths):
        meta = json.loads((path / "source.json").read_text())
        if meta["basis"] != key:
            raise ValueError("retry receipts use a different visual encoder, response or horizon")
        files = {}
        for file in sorted(path.glob("rows_*.npz")):
            with file.open("rb") as raw:
                digest = hashlib.file_digest(raw, "sha256").digest()
            files[digest] = file
        overlap = [i for i, (_, old) in enumerate(recordings) if old.keys() & files.keys()]
        for i in reversed(overlap):
            seed, old = recordings.pop(i)
            if seed != meta["seed"]:
                raise ValueError("duplicate retry receipts disagree on their random seed")
            files = old | files
        recordings.insert(min(overlap, default=len(recordings)), (meta["seed"], files))
    for stream, (seed, files) in enumerate(sorted(recordings, key=lambda r: (r[0], min(r[1], default=b"")))):
        source = []
        for digest, file in sorted(files.items(), key=lambda item: (item[1].name, item[0])):
            receipt.update(digest)
            with np.load(file, allow_pickle=False) as z:
                source.append({k: z[k] for k in z.files})
        if source:
            columns = (*fields, "start") if all("start" in r for r in source) else fields
            source = {k: np.concatenate([r[k] for r in source]) for k in columns}
            values, ids = np.unique(source["body"], return_inverse=True)
            source["body"] = np.array([groups.setdefault((seed, int(b)), len(groups)) for b in values])[ids]
            source["stream"] = np.full(len(ids), stream)
            rows.append(source)
    if not rows:
        raise ValueError("no randomized retry receipts")
    columns = (*fields, "stream", "start") if all("start" in r for r in rows) else fields
    data = {k: np.concatenate([r[k] for r in rows]) for k in columns}
    if any(data[k].dtype != np.bool_ for k in ("delivered", "completed", "randomized")):
        raise ValueError("retry receipt flags must be boolean")
    if (data["completed"] & ~data["delivered"]).any() or (data["after"][~data["completed"]] != 0).any():
        raise ValueError("incomplete or undelivered retry cannot carry a measured outcome")
    result = {k: data[k] for k in ("h", "original_pad", "detour_pad", "before", "after", "body")}
    result["randomized"] = data["randomized"] & data["delivered"]
    if "start" in data:
        result.update(start=data["start"], stream=data["stream"], span=span, assigned=data["randomized"])
    change = (data["original_pad"] != data["detour_pad"]).any(1)
    counts = {name: {k: int(data[k][take].sum()) for k in ("delivered", "completed")} | {"assigned": int(take.sum())}
              for name, take in (("repeat", ~change), ("detour", change))}
    return result, receipt.hexdigest(), counts


class RetryHead(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.register_buffer("armed", torch.tensor(False))
        self.register_buffer("family_gain", torch.zeros(2))
        self.register_buffer("projection", torch.zeros(d + NA + 1, 6))
        self.register_buffer("weights", torch.zeros(7, NA))
        self.register_buffer("covariance", torch.zeros(7, NA, 7, NA))
        self.register_buffer("stick_support", torch.zeros(STICK, STICK, dtype=torch.bool))
        self.register_buffer("button_support", torch.zeros(NB, 2, 2, dtype=torch.bool))
        self.register_buffer("control_support", torch.zeros(STICK, dtype=torch.bool))
        self.register_buffer("noise", torch.zeros(()))

    def install(self, learned):
        if not learned:
            return
        own = self.state_dict()
        family = learned.keys() == {"family_gain"}
        if (not family and learned.keys() != own.keys() - {"armed", "family_gain"}) or any(own[k].shape != v.shape or not v.isfinite().all() for k, v in learned.items()):
            raise ValueError("invalid learned retry controller")
        self.load_state_dict({**own, "family_gain": torch.zeros_like(self.family_gain), **learned, "armed": self.armed.new_tensor(True)})

    def forward(self, h, original):
        from couch.agent.control_retry import retry_bias
        return retry_bias(h, original, dict(self.named_buffers()) if self.armed else None)


def scene_motion(images):
    total = np.zeros((6, 8, 2), np.float32)
    for left, right in zip(images, images[1:]):
        flow = cv2.calcOpticalFlowFarneback(left, right, None, .5, 3, 11, 3, 5, 1.1, 0)
        cells = flow.reshape(6, 12, 8, 12, 2).transpose(0, 2, 1, 3, 4).reshape(6, 8, 144, 2)
        total += np.median(cells, axis=2)
    return np.linalg.norm(total, axis=-1).mean() / (len(images) - 1)


class Retry:
    def __init__(self, net, n, span, seed, run, collect):
        if not net.steer_grid_count.item() or span < 2:
            raise ValueError("retry control needs a calibrated native visual action read and its horizon")
        self.n, self.span, self.collect = n, span, collect
        self.rng = np.random.default_rng(seed + 601)
        gain = None if collect else net.retry.family_gain
        self.family = 1 + int(gain.argmax()) if gain is not None and (gain > 0).any() else 0
        self.rest = int(net.steer_grid_actions[:, -1].argmin())
        self.screens = torch.empty(span + 1, n, *GRID, K, dtype=torch.int8, device=net.words.device)
        self.images = np.empty((span + 1, n, 72, 96), np.uint8) if collect else None
        self.repeats = np.zeros(n, int)
        self.last = np.full((n, NB + 1), -1)
        self.life = np.full(n, -1)
        self.previously_eligible = np.zeros(n, bool)
        self.last_tick = None
        self.next = np.zeros(n, int)
        self.trials, self.rows = {}, []
        self.path = Path(run) / "retry"
        if collect:
            self.path.mkdir(exist_ok=False)
            (self.path / "source.json").write_text(json.dumps({"basis": basis(net, span), "horizon": span, "seed": seed}) + "\n")

    def ranks(self, net, t, bodies, original):
        from couch.agent.steer_goal import token_goal_scores
        span = self.span
        idx = np.asarray(bodies)
        start, end = (t - span) % (span + 1), t % (span + 1)
        scores = token_goal_scores(net, self.screens[start, idx], self.screens[end, idx])
        wanted = scores.gather(1, torch.as_tensor(original[:, :1], device=scores.device).long())
        return ((scores < wanted).float() + .5 * (scores == wanted)).mean(1).cpu().numpy()

    def effects(self, t, bodies, ranks):
        span = self.span
        clock = (t - span + np.linspace(0, span, min(10, span + 1)).round().astype(int)) % (span + 1)
        distance = np.array([scene_motion(self.images[clock, i]) for i in bodies])
        return ranks * np.log1p(distance)

    def finish(self, i, after, delivered, completed):
        q = self.trials.pop(i)
        if self.collect:
            self.rows.append({**q, "body": i, "after": after, "delivered": delivered, "completed": completed})
            if len(self.rows) >= 64:
                self.flush()

    def flush(self):
        if self.rows:
            first = self.rows[0]
            name = self.path / f"rows_{first['start']:09}_{first['body']:04}.npz"
            tmp = name.with_suffix(".tmp.npz")
            np.savez(tmp, **{k: np.stack([r[k] for r in self.rows]) for k in first})
            tmp.replace(name)
            self.rows.clear()

    def close(self):
        for i in list(self.trials):
            self.finish(i, 0., False, False)
        self.flush()

    @torch.no_grad()
    def step(self, t, net, tokens, frames, h, incoming, received, lit, lids, hp, held, fresh, kind, available, endpoint=None):
        k, n = self.span, self.n
        if self.last_tick is not None and t != self.last_tick + 1:
            received = np.zeros(n, bool)
            endpoint = None
        self.last_tick = t
        eligible_screen = lit & available
        same = received & eligible_screen & self.previously_eligible & (lids == self.life)
        self.previously_eligible[:] = eligible_screen
        self.repeats = np.where(same, np.where((incoming == self.last).all(1), self.repeats + 1, 1), 0)
        self.last[:] = incoming
        self.life[:] = lids
        self.screens[t % (k + 1)].copy_(tokens)
        if self.collect:
            for i, frame in enumerate(frames):
                small = cv2.resize(frame, (96, 72), interpolation=cv2.INTER_AREA)
                self.images[t % (k + 1), i] = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        done = []
        for i, q in list(self.trials.items()):
            age = t - q["start"]
            expected = q["detour_pad"] if age <= k else q["original_pad"]
            boundary = not self.collect and age in (1, k + 1) and endpoint is not None and endpoint[i]
            if not (received[i] or boundary) or not np.array_equal(expected, incoming[i]):
                self.finish(i, 0., False, False)
            elif not lit[i] or lids[i] != q["life"]:
                self.finish(i, 0., True, False)
            elif not available[i]:
                self.finish(i, 0., False, False)
            elif age == 2*k:
                done.append(i)
        if done:
            effects = np.zeros(len(done))
            if self.collect:
                ranks = self.ranks(net, t, done, np.stack([self.trials[i]["original_pad"] for i in done]))
                effects = self.effects(t, done, ranks)
            for i, effect in zip(done, effects):
                self.finish(i, float(effect), True, True)
        eligible = np.flatnonzero(available & (self.repeats >= k) & (incoming[:, 0] != self.rest) & (self.next <= t)
                                  & ((t + np.arange(n)) % k == 0)) if t >= k else []
        if len(eligible):
            ranks = self.ranks(net, t, eligible, incoming[eligible])
            take = ranks <= .5
            eligible = eligible[take]
            before = self.effects(t, eligible, ranks[take]) if self.collect else np.zeros(len(eligible))
            for i, initial in zip(eligible, before):
                original = incoming[i].copy()
                detour = original.copy()
                if self.collect or self.family:
                    arm = self.rng.integers(3) if self.collect else self.family
                    if arm == 1:
                        other = self.rng.integers(STICK - 1)
                        detour[0] = other + int(other >= original[0])
                    elif arm == 2:
                        detour[1 + self.rng.integers(NB)] ^= 1
                else:
                    from couch.agent.control_retry import best_retry
                    p = torch.as_tensor(original[None], device=h.device)
                    detour = best_retry(net.retry(h[i:i+1].float(), p), p)[0].cpu().numpy().astype(original.dtype)
                    if np.array_equal(detour, original):
                        continue
                self.trials[i] = dict(start=t, life=int(lids[i]), original_pad=original, detour_pad=detour,
                                      before=float(initial), h=h[i].detach().half().cpu().numpy() if self.collect else None,
                                      randomized=self.collect)
                self.next[i] = t + 4*k
        active = np.zeros(n, bool)
        for i, q in self.trials.items():
            active[i] = True
            hp[i] = q["detour_pad"] if t - q["start"] < k else q["original_pad"]
        held[active] = (hp[active] == incoming[active]).all(1)
        fresh[active], kind[active] = False, 6
        return active
