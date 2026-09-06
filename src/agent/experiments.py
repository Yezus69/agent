"""Retain the consequences of the agent's own executed controller sequences."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from agent.replay import FLAG_BLACK, FLAG_CUT, FLAG_RESTART


@dataclass
class ExperimentConfig:
    enabled: bool = True
    recall: bool = True
    window_steps: int = 32
    capacity: int = 4096


@dataclass
class _Trial:
    id: int
    inst: int
    family: int
    limit: int
    proposal: np.ndarray
    proposal_prior: np.ndarray
    proposal_action: np.ndarray
    sequence: np.ndarray | None = None
    goal: np.ndarray | None = None
    expected: list = field(default_factory=list)
    actions: list = field(default_factory=list)
    ends: deque = field(default_factory=lambda: deque(maxlen=3))
    start: np.ndarray | None = None
    prior: np.ndarray | None = None
    previous_action: np.ndarray | None = None
    observed: int = 0
    cut: bool = False
    clear: int = 0
    settling_steps: int = 0
    invalid: bool = False
    dead: bool = False


class Experiments:
    """Passive recording during exploration; empirical sequence recall for visual goals.

    Collection never changes a supplied controller action. A proposed input becomes
    evidence only when observe receives that exact input with its execution token.
    """

    def __init__(self, N, feat_dim, space, cfg=None):
        self.N, self.feat_dim, self.space = int(N), int(feat_dim), space
        self.cfg = cfg or ExperimentConfig()
        if self.cfg.capacity < 1 or self.cfg.window_steps < 1:
            raise ValueError("sequence memory needs positive capacity and window_steps")
        self.dim = min(128, self.feat_dim)
        fixed = np.random.default_rng(871231)
        self._bucket = fixed.integers(self.dim, size=self.feat_dim)
        self._sign = fixed.choice(np.array([-1.0, 1.0], np.float32), self.feat_dim)
        C, H, D = self.cfg.capacity, space.n_heads, self.dim
        for name in ("starts", "priors", "ends", "proposal_starts", "proposal_priors"):
            setattr(self, name, np.zeros((C, D), np.float32))
        for name in ("previous_actions", "proposal_actions"):
            setattr(self, name, np.zeros((C, H), np.int64))
        self.family_ids = np.full(C, -1, np.int64)
        self.trial_ids = np.full(C, -1, np.int64)
        self.lengths = np.zeros(C, np.int64)
        self.deaths = np.zeros(C, np.float32)
        self.recalled = np.zeros(C, bool)
        self.actions = [None] * C
        self.canonical = [None] * C
        self.n = self.total = self._next_id = self._next_family = self._time = 0
        self._active, self._settling = [None] * self.N, [None] * self.N
        self._trials = {}
        self._recent = [deque(maxlen=32) for _ in range(self.N)]
        self._before = [None] * self.N
        self._last_action = [space.neutral() for _ in range(self.N)]
        self._opaque = np.zeros(self.N, bool)
        self.stats = dict(collected=0, goal_recalled=0, completed=0, prefixes=0, interrupted=0, mismatches=0, cuts=0, death_reports=0)

    def _project(self, features):
        x = np.asarray(features, np.float32)
        single = x.ndim == 1
        x = x.reshape(-1, self.feat_dim)
        y = x.copy() if self.dim == self.feat_dim else np.stack([
            np.bincount(self._bucket, weights=row * self._sign, minlength=self.dim) for row in x]).astype(np.float32)
        y /= np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-8)
        return y[0] if single else y

    def _context(self, feat, previous, action):
        if not self.n:
            return np.zeros(0, np.int64), np.zeros(0, np.float32)
        q, p = self._project(feat), self._project(previous)
        sims = 0.65 * np.einsum("nd,d->n", self.proposal_starts[:self.n], q, optimize=False)
        sims += 0.35 * np.einsum("nd,d->n", self.proposal_priors[:self.n], p, optimize=False)
        sims -= 0.03 * (self.proposal_actions[:self.n] != action).mean(axis=1)
        rows = np.flatnonzero(sims >= max(0.92, float(sims.max()) - 0.035))
        return rows, np.exp((sims[rows] - sims[rows].max()) / 0.025) if len(rows) else np.zeros(0, np.float32)

    def _new(self, i, feat, previous, action, *, source=None, goal=None):
        family = self._next_family if source is None else int(self.family_ids[source])
        self._next_family += int(source is None)
        sequence = None if source is None else self.canonical[source].copy()
        trial = _Trial(self._next_id, i, family, self.cfg.window_steps if sequence is None else len(sequence),
                       self._project(feat), self._project(previous), np.asarray(action, np.int64).copy(),
                       sequence=sequence, goal=goal, invalid=bool(self._opaque[i]))
        self._next_id += 1
        self._trials[trial.id], self._active[i] = trial, trial.id
        self.stats["collected" if source is None else "goal_recalled"] += 1
        return trial

    def act(self, i, feat, prev_feat, prev_action, candidate_action):
        """Return the supplied exploration action unchanged, tagged for passive recording."""
        candidate = np.asarray(candidate_action, np.int64).copy()
        if not self.cfg.enabled:
            return candidate, -1
        trial = self._trials.get(self._settling[i] if self._settling[i] is not None else self._active[i])
        if trial is not None and trial.sequence is not None:
            self.interrupt(i)
            trial = None
        if trial is None or (not trial.cut and len(trial.expected) >= trial.limit):
            # Delay 1 leaves the old final action in flight. Pipeline the next window without
            # changing its input, retaining the old token until its actual outcome arrives.
            trial = self._new(i, feat, prev_feat, prev_action)
        trial.expected.append(candidate.copy())
        return candidate, trial.id

    def toward(self, i, feat, prev_feat, prev_action, goal):
        """Replay an observed improvement toward the visual goal, or abstain for the pilot."""
        if not self.cfg.enabled or not self.cfg.recall:
            return None
        g = self._project(goal)
        trial = self._trials.get(self._settling[i] if self._settling[i] is not None else self._active[i])
        if trial is not None:
            if trial.sequence is not None and (trial.cut or float(trial.goal @ g) > 0.995):
                return self._emit(trial)
            self.interrupt(i)
        rows, w = self._context(feat, prev_feat, prev_action)
        if not len(rows):
            return None
        progress = (self.ends[rows] - self.starts[rows]) @ g
        best, best_score = None, 0.01
        for family in np.unique(self.family_ids[rows]):
            mask = self.family_ids[rows] == family
            weights, ix = w[mask], rows[mask]
            mass = float(weights.sum())
            neff = mass * mass / float(weights @ weights)
            gain = float(weights @ progress[mask]) / mass
            spread = float(weights @ (progress[mask] - gain) ** 2) / mass
            risk = float(weights @ self.deaths[ix]) / (mass + 1.0)
            score = neff / (neff + 2.0) * (gain - np.sqrt(spread / neff)) - 0.4 * risk
            safe = np.flatnonzero(mask & (self.deaths[rows] == 0))
            if len(safe) and score > best_score:
                best, best_score = int(rows[safe[np.argmax(progress[safe])]]), score
        if best is None:
            return None
        return self._emit(self._new(i, feat, prev_feat, prev_action, source=best, goal=g))

    def _emit(self, trial):
        k = len(trial.expected)
        action = trial.sequence[k].copy() if k < len(trial.sequence) else self.space.neutral()
        trial.expected.append(action.copy())
        return action, trial.id

    def interrupt(self, i):
        for tid in set((self._active[i], self._settling[i])):
            trial = self._trials.get(tid)
            if trial is not None:
                self.stats["interrupted"] += 1
                keep = (not trial.invalid and not trial.cut and not self._opaque[i]
                        and trial.start is not None and bool(trial.actions) and bool(trial.ends))
                if keep and trial.sequence is not None:
                    # A stopped replay established only this executed prefix, not the outcome of
                    # its full canonical program. Give the shorter behavior its own evidence family.
                    trial.family = self._next_family
                    self._next_family += 1
                    trial.sequence = np.asarray(trial.actions, np.int64).copy()
                trial.invalid = not keep
                self._finish(trial, prefix=keep)   # retire now; a queued but unobserved tail cannot extend this record
        self._active[i], self._settling[i] = None, None

    def _finish(self, trial, *, prefix=False):
        if not trial.invalid and trial.start is not None and trial.ends:
            row = self.total % self.cfg.capacity
            end = np.mean(trial.ends, axis=0)
            end /= max(float(np.linalg.norm(end)), 1e-8)
            self.starts[row], self.priors[row], self.ends[row] = trial.start, trial.prior, end
            self.previous_actions[row] = trial.previous_action
            self.proposal_starts[row], self.proposal_priors[row] = trial.proposal, trial.proposal_prior
            self.proposal_actions[row] = trial.proposal_action
            self.family_ids[row], self.trial_ids[row] = trial.family, trial.id
            self.deaths[row], self.lengths[row] = float(trial.dead), len(trial.actions)
            self.recalled[row] = trial.sequence is not None
            self.actions[row] = np.asarray(trial.actions, np.int64)
            self.canonical[row] = self.actions[row].copy() if trial.sequence is None else trial.sequence.copy()
            self._recent[trial.inst].append((self._time, row, trial.id))
            self.total += 1
            self.n = min(self.total, self.cfg.capacity)
            self.stats["prefixes" if prefix else "completed"] += 1
        self._trials.pop(trial.id, None)
        if self._active[trial.inst] == trial.id:
            self._active[trial.inst] = None
        if self._settling[trial.inst] == trial.id:
            self._settling[trial.inst] = None

    def observe(self, before_feats, executed_actions, after_feats, trial_ids, flags):
        before, after = self._project(before_feats), self._project(after_feats)
        self._time += 1
        for i in range(self.N):
            a, tid, flag = np.asarray(executed_actions[i], np.int64), int(trial_ids[i]), int(flags[i])
            if flag & FLAG_RESTART:
                for old in list(self._trials.values()):
                    if old.inst == i:
                        old.invalid = True
                        self._finish(old)
                self._before[i], self._last_action[i], self._opaque[i] = None, self.space.neutral(), False
                continue
            settling = self._trials.get(self._settling[i])
            if settling is not None and settling.id != tid:
                settling.invalid = True       # a foreign continuation is not this sequence's outcome
                self._finish(settling)
            trial = self._trials.get(tid)
            if trial is not None and trial.inst == i:
                matches = trial.observed < len(trial.expected) and np.array_equal(a, trial.expected[trial.observed])
                if not matches or trial.invalid:
                    self.stats["mismatches"] += int(not matches)
                    trial.invalid = True
                    self._finish(trial)
                else:
                    trial.observed += 1
                    if trial.start is None:
                        trial.start = before[i].copy()
                        trial.prior = (self._before[i] if self._before[i] is not None else before[i]).copy()
                        trial.previous_action = self._last_action[i].copy()
                        trial.invalid = bool(self._opaque[i])
                    trial.actions.append(a.copy())
                    if flag & (FLAG_CUT | FLAG_BLACK):
                        self.stats["cuts"] += int(not trial.cut)
                        trial.cut, trial.clear = True, 0
                        trial.ends.clear()
                        self._settling[i] = trial.id
                    elif trial.cut:
                        trial.clear += 1
                    if not flag & FLAG_BLACK:
                        trial.ends.append(after[i].copy())
                    if trial.cut:
                        trial.settling_steps += 1
                        trial.invalid |= trial.settling_steps >= 2 * max(self.cfg.window_steps, trial.limit)
                    complete = trial.clear >= 3 if trial.cut else len(trial.actions) >= trial.limit
                    if complete or trial.invalid:
                        self._finish(trial)
            self._opaque[i] = bool(flag & FLAG_BLACK)
            self._before[i], self._last_action[i] = before[i].copy(), a.copy()
            for old in list(self._trials.values()):
                if old.inst == i and old.id not in (self._active[i], self._settling[i]) and old.observed == len(old.expected):
                    old.invalid = True
                    self._finish(old)

    def note_death(self, i):
        self.stats["death_reports"] += 1
        for when, row, tid in self._recent[i]:
            if self._time - when <= self.cfg.window_steps and self.trial_ids[row] == tid:
                self.deaths[row] = 1.0
        for trial in self._trials.values():
            if trial.inst == i:
                trial.dead = True

    @staticmethod
    def _path(path):
        path = Path(path)
        return path if path.suffix == ".npz" else path / "experiments.npz"

    def save(self, path):
        path = self._path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        names = ("starts", "priors", "ends", "previous_actions", "proposal_starts", "proposal_priors", "proposal_actions",
                 "family_ids", "trial_ids", "deaths", "lengths", "recalled")
        data = {name: getattr(self, name)[:self.n] for name in names}
        actions = np.concatenate(self.actions[:self.n]) if self.n else np.empty((0, self.space.n_heads), np.int64)
        canonical = np.concatenate(self.canonical[:self.n]) if self.n else actions.copy()
        temporary = path.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, **data, actions=actions, canonical=canonical,
                            canonical_lengths=np.array([len(a) for a in self.canonical[:self.n]], np.int64), sizes=np.array(self.space.sizes),
                            meta=np.array([self.feat_dim, self.total, self._next_id, self.cfg.capacity, self._next_family]))
        temporary.replace(path)

    def load(self, path):
        path = self._path(path)
        if not path.exists():
            return
        with np.load(path, allow_pickle=False) as data:
            meta = data["meta"]
            if int(meta[0]) != self.feat_dim or not np.array_equal(data["sizes"], self.space.sizes):
                raise ValueError("sequence memory belongs to different eyes or controller")
            families = data["family_ids"]
            count = len(families)
            capacity = int(meta[3])
            if capacity != self.cfg.capacity or count > self.cfg.capacity:
                raise ValueError("sequence memory capacity differs from configured capacity")
            for name in ("starts", "priors", "ends", "previous_actions", "trial_ids", "deaths", "lengths",
                         "proposal_starts", "proposal_priors", "proposal_actions", "recalled"):
                getattr(self, name)[:count] = data[name]
            self.family_ids[:count] = families
            self.actions[:count] = list(np.split(data["actions"], np.cumsum(self.lengths[:count])[:-1])) if count else []
            self.canonical[:count] = list(np.split(data["canonical"], np.cumsum(data["canonical_lengths"])[:-1])) if count else []
            self.n, self.total, self._next_id = count, int(meta[1]), int(meta[2])
            self._next_family = int(meta[4])
        self._active, self._settling, self._trials = [None] * self.N, [None] * self.N, {}
        self._before, self._last_action = [None] * self.N, [self.space.neutral() for _ in range(self.N)]
        self._opaque[:] = False
        self._recent = [deque(maxlen=32) for _ in range(self.N)]

    def summary(self):
        return {**self.stats, "records": self.n, "total_records": self.total, "active": len(self._trials),
                "dangerous_records": int((self.deaths[:self.n] > 0).sum()), "recall": bool(self.cfg.recall)}


__all__ = ["ExperimentConfig", "Experiments"]
