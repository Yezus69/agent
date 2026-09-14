from collections import deque

import numpy as np
import torch

from couch.runtime.probe import neutral


def phi(area, cx, cy):
    return 0.5 * np.sqrt(area) + 0.5 * (1 - np.hypot(cx - 0.5, cy - 0.5) / 0.71)


def controls(spec):
    rows, names, sticks, slot = [], [], [], 0
    base = neutral(spec)
    for name, kind, n in spec.factors:
        if kind == "grid":
            for c in range(n):
                if c != base[slot]:
                    a = base.copy()
                    a[slot] = c
                    rows.append(a)
                    names.append(name)
                    sticks.append(True)
            slot += 1
        else:
            for j in range(n):
                a = base.copy()
                a[slot + j] = 1
                rows.append(a)
                names.append(spec.names[name][j])
                sticks.append(False)
            slot += n
    return np.stack(rows), names, np.array(sticks)


class Effects:
    def __init__(self, cfg, spec, device="cpu"):
        self.cfg = cfg
        a, self.names, _ = controls(spec)
        self.actions = torch.tensor(a, device=device)
        n = len(a)
        self.mean = torch.zeros(n, 3, device=device)
        self.persist = torch.zeros_like(self.mean)
        self.count, self.total, self.fast, self.slow, self.bad, self.resets = torch.zeros(6, n, device=device)
        self.trusted = torch.ones(n, dtype=torch.bool, device=device)
        self.prev = torch.zeros(3, device=device)
        self.prev_valid = torch.zeros((), dtype=torch.bool, device=device)
        self.reset_pending = 0

    def reset(self):
        if self.mean.is_cuda:
            self.reset_pending = 1
        else:
            self.mean.zero_()
            self.count.zero_()
            self.prev_valid.zero_()

    def rebase(self):
        if self.mean.is_cuda:
            if self.reset_pending != 1:
                self.reset_pending = 2
        else:
            self.prev_valid.zero_()

    def estimate(self):
        c = self.cfg["persistent_prior_count"]
        return torch.where(
            self.trusted[:, None], (self.count[:, None] * self.mean + c * self.persist) / (self.count[:, None] + c), 0
        )

    def update(self, target, active, exposure, ambiguous, reset=None, reacquired=None):
        c, tr = self.cfg, self.cfg["trust"]
        if reset is not None:
            self.mean.masked_fill_(reset == 1, 0)
            self.count.masked_fill_(reset == 1, 0)
            self.prev_valid.logical_and_(reset == 0)
        y = torch.stack([(target[2] + c["area_eps"]).log(), target[0], target[1]])
        valid = active.bool() & (target[3] == 0)
        sample = (self.actions == exposure).all(-1) & valid & self.prev_valid & ~ambiguous.bool()
        if reacquired is not None:
            sample &= ~reacquired.bool()
        delta = y - self.prev
        error = (delta - self.estimate()).abs().mean(-1)
        fast = torch.where(
            ~self.trusted & (self.fast == 0),
            error,
            tr["residual_ema_fast"] * self.fast + (1 - tr["residual_ema_fast"]) * error,
        )
        slow = torch.where(
            self.total == 0, error, tr["residual_ema_slow"] * self.slow + (1 - tr["residual_ema_slow"]) * error
        )
        bad = torch.where(fast > tr["distrust_factor"] * slow, self.bad + 1, 0)
        reset = sample & self.trusted & (bad >= tr["distrust_samples"])
        retrust = sample & ~self.trusted & (fast < tr["retrust_factor"] * slow)
        self.trusted.copy_((self.trusted | retrust) & ~reset)
        self.fast.copy_(torch.where(reset, 0, torch.where(sample, fast, self.fast)))
        self.slow.copy_(torch.where(sample, slow, self.slow))
        self.bad.copy_(torch.where(reset, 0, torch.where(sample, bad, self.bad)))
        self.mean.copy_(
            torch.where(
                reset[:, None],
                0,
                torch.where(sample[:, None], c["ema"] * self.mean + (1 - c["ema"]) * delta, self.mean),
            )
        )
        self.persist.lerp_(delta.expand_as(self.persist), sample[:, None] * (1 - c["persistent_ema"]))
        self.count.copy_(torch.where(reset, 0, self.count + sample))
        self.total.add_(sample)
        self.resets.add_(reset)
        self.prev.copy_(y)
        self.prev_valid.copy_(valid)

    def camera(self):
        c = self.cfg["camera_class"]
        return (
            (self.persist[:, 1].abs() > c["min_abs_dcx_per_tick"])
            & (self.persist[:, 0].abs() < c["max_abs_dlogarea_per_tick"])
            & (self.total >= c["min_samples"])
        )


class Servo:
    def __init__(self, cfg, spec, hz, rng):
        self.cfg, self.hz, self.rng = cfg, hz, rng
        self.actions, _, self.sticks = controls(spec)
        self.history = deque(maxlen=cfg["handoff_instances"])
        self.first = None
        self.instance, self.handoffs, self.eps = None, 0, 0.0
        self.gain_mean, self.gain_var = 0.0, cfg["std_gains_init"] ** 2
        self.elapsed, self.progress, self.stalled = np.zeros((3, 2))
        self.yields, self.yielded = [False, False], None
        self.reset(0)

    def reset(self, t):
        self.best, self.hold_until, self.choice = None, t, -1
        self.lost_off = False
        self.lost_since, self.hold_phi, self.last_t = None, 0.0, t
        self.owner = 0

    def act(self, t, instance, goal_type, target, active, reacquired, mean, count, trusted, camera):
        if instance != self.instance:
            if self.elapsed.sum():
                self.history.append((self.progress.copy(), self.elapsed.copy()))
            self.elapsed.fill(0)
            self.progress.fill(0)
            self.stalled.fill(0)
            self.yields, self.yielded = [False, False], None
            self.reset(t)
            self.instance = instance
        if not active or goal_type not in self.cfg["goal_types"]:
            self.last_t = t
            return None
        c, tracked = self.cfg, not bool(target[3])
        if self.first is None:
            self.first = t
        self.eps = c["eps_start"] + (c["eps_end"] - c["eps_start"]) * min(
            1, (t - self.first) / (60 * self.hz * c["anneal_min"])
        )
        if len(self.history) == self.history.maxlen:
            progress = np.stack([x[0] for x in self.history]).sum(0)
            elapsed = np.stack([x[1] for x in self.history]).sum(0)
            rates = progress / np.maximum(elapsed, 1)
            if elapsed.min() > 0 and rates[0] >= c["handoff_rate_ratio"] * rates[1]:
                self.eps = 0
        if self.yielded is not None:
            self.eps = 1 - self.yielded
        if reacquired:
            self.lost_since, self.lost_off, self.hold_until = None, False, t
        if not tracked:
            self.hold_until, self.last_t = t, t
            if self.lost_since is None:
                self.lost_since, self.owner = t, int(self.rng.random() < self.eps)
            if self.lost_off:
                return None
            dirs = target[4:8]
            direction = np.array([dirs[2] - dirs[3], dirs[0] - dirs[1]])
            pool = camera & trusted
            if not dirs.any() or not pool.any() or t - self.lost_since >= c["lost_camera_s"] * self.hz:
                self.lost_off = True
                self.handoffs += 1
                return None
            gain, idx = np.where(pool, mean[:, 1:3] @ direction, -np.inf), np.flatnonzero(pool)
            sweep = idx[(t - self.lost_since) // (2 * self.hz) % len(idx)]
            self.choice = int(gain.argmax() if gain.max() > 0 else sweep)
            return self.actions[self.choice] if self.owner else None
        if self.lost_off:
            return None
        self.lost_since = None
        p = phi(target[2], target[0], target[1])
        if self.best is None:
            self.best, self.hold_phi, self.last_t = p, p, t
        self.elapsed[self.owner] += max(0, t - self.last_t)
        self.stalled[self.owner] += max(0, t - self.last_t)
        self.last_t = t
        if p > self.best:
            self.progress[self.owner] += p - self.best
            self.best, self.stalled[self.owner] = p, 0
        if self.stalled[self.owner] >= c["no_progress_s"] * self.hz:
            if not self.yields[self.owner]:
                self.yields[self.owner], self.yielded, self.hold_until = True, self.owner, t
                self.handoffs += 1
                self.eps = 1 - self.owner
            self.stalled.fill(0)
        if t >= self.hold_until or (self.owner and self.choice >= 0 and not trusted[self.choice]):
            gain = p - self.hold_phi
            d = c["ema"]
            self.gain_var = d * self.gain_var + (1 - d) * (gain - self.gain_mean) ** 2
            self.gain_mean = d * self.gain_mean + (1 - d) * gain
            self.hold_phi, self.hold_until = p, t + c["hold_ticks"]
            self.owner = int(self.rng.random() < self.eps)
            y = np.array([np.log(target[2] + c["area_eps"]), target[0], target[1]]) + c["hold_ticks"] * mean
            pred = phi(np.clip(np.exp(y[:, 0]) - c["area_eps"], 0, 1), np.clip(y[:, 1], 0, 1), np.clip(y[:, 2], 0, 1))
            score = pred - p + c["ucb_std_frac"] * np.sqrt(self.gain_var) / np.sqrt(count + 1)
            allowed = trusted & self.sticks
            self.choice = int(np.where(allowed, score, -np.inf).argmax()) if allowed.any() else -1
        return self.actions[self.choice] if self.owner and self.choice >= 0 else None
