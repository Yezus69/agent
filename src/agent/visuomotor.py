"""Learn to approach visible landmarks by interventions on the controller.

The slow mind supplies image coordinates, never actions. A trial holds one
input, releases it, and observes the target relative to the controlled body.
This cancels shared camera translation. An online, contextual response model
chooses subsequent trials; neither controller handedness nor a route is given.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import json
import numpy as np
import cv2

from agent.landmarks import ScreenLandmarkTracker, background_motion
from agent.replay import FLAG_BLACK, FLAG_CUT, FLAG_RESTART


class ResponseMemory:
    CONTEXT_ENCODING = "spatial-countsketch-step-v2"
    EFFECT_POLICY = "released-until-still-v2"

    def __init__(self, space, path, seed=0, capacity=4096):
        self.path, self.capacity = Path(path), capacity
        self.rng = np.random.default_rng(seed)
        self._context_maps = {}
        # Physical axis values describe the controller, not their effects in the world.
        vectors = space.axis_vectors()
        mag = np.linalg.norm(vectors, axis=1)
        geometric = space.heads[space.axis].kind == "axis" and mag.max() > 0.01
        moves = np.flatnonzero(mag >= mag.max() * 0.9) if geometric else np.arange(1, space.heads[space.axis].size)
        actions = [space.neutral()]
        for value in moves:
            a = space.neutral()
            a[space.axis] = value
            actions.append(a)
        self.n_move = len(actions)
        for head, spec in enumerate(space.heads):
            if head == space.axis:
                continue
            for value in range(1, spec.size):
                for move in [0, *moves]:
                    a = space.neutral()
                    a[space.axis] = move
                    a[head] = value
                    actions.append(a)
        self.actions = np.asarray(actions)
        if not geometric:
            self.n_move = len(actions)
        self.commands = np.concatenate(
            [
                vectors[self.actions[:, space.axis]] if geometric else
                (self.actions[:, space.axis, None] == np.arange(1, space.heads[space.axis].size)).astype(np.float32),
                *[
                    (self.actions[:, h, None] == np.arange(1, s.size)).astype(
                        np.float32
                    )
                    for h, s in enumerate(space.heads)
                    if h != space.axis
                ],
            ],
            axis=1,
        )
        self.x, self.y, self.contexts = [], [], []
        self.groups = []
        self.ordinals = []
        self.group_steps = {}
        self.group_commands = {}
        self.group_priority = {}
        self.effect_windows = {}
        self.field_mode = False
        self._effect_cache = {}
        self._next_group = self.transitions = 0
        self.attempts = np.zeros(len(actions), np.int64)
        self.failures = np.zeros(len(actions), np.int64)
        if self.path.exists():
            with np.load(self.path) as z:
                if "context_encoding" not in z or str(z["context_encoding"].item()) != self.CONTEXT_ENCODING:
                    raise ValueError("saved response contexts use a different spatial encoding; use a fresh response memory")
                if not np.array_equal(z["actions"], self.actions):
                    raise ValueError(
                        "controller changed since visual response memory was saved"
                    )
                self.x, self.y, self.contexts = (
                    list(z["x"]),
                    list(z["y"]),
                    list(z["contexts"]),
                )
                self.groups = list(z["groups"].astype(np.int64))
                # Storage positions are not time after reservoir replacement.
                # Older memories keep their observations, but cannot certify a
                # complete intervention prefix without recorded sequence numbers.
                self.ordinals = list(z["ordinals"].astype(np.int64)) if "ordinals" in z else [-1] * len(self.groups)
                for group, ordinal in zip(self.groups, self.ordinals):
                    self.group_steps[int(group)] = max(self.group_steps.get(int(group), 0), int(ordinal) + 1)
                if "group_commands" in z:
                    self.group_commands = {int(g): int(k) for g, k in z["group_commands"]}
                if "group_priority" in z:
                    self.group_priority = {int(g): float(p) for g, p in z["group_priority"]}
                if "effect_windows" in z:
                    same_policy = "effect_policy" in z and str(z["effect_policy"].item()) == self.EFFECT_POLICY
                    self.effect_windows = {int(g): (int(h), int(r)) if same_policy else (-1, -1)
                                           for g, h, r in z["effect_windows"]}
                for group in set(self.groups):
                    if int(group) not in self.group_priority:
                        self.group_priority[int(group)] = float(self.rng.random())
                self._next_group = max(int(z["next_group"]), max(self.groups, default=-1) + 1)
                self.transitions = int(z["transitions"])
                self.attempts = z["attempts"].copy()
                self.failures = z["failures"].copy() if "failures" in z else self.failures
            # Unusable effect labels must not occupy the live reservoir or defeat
            # new valid observations with their old retention priorities.
            incompatible = [g for g, (h, r) in self.effect_windows.items() if h < 1 or r < 0]
            self.discard_groups(incompatible)
            self.prune_group_metadata()
            self.field_mode = bool(self.effect_windows)

    def design(self, error, velocity):
        u = self.commands
        return np.concatenate(
            [
                np.ones((len(u), 1)),
                u,
                u * error[0],
                u * error[1],
                np.broadcast_to(velocity, (len(u), 2)),
            ],
            axis=1,
        )

    def context(self, feat, error, perspective):
        # Flattened DINO entries retain both channel and image cell. Averaging
        # contiguous blocks erased every spatial permutation of its twelve cells.
        f = np.asarray(feat, np.float32).reshape(-1)
        if len(f) not in self._context_maps:
            fixed = np.random.default_rng(871231)
            self._context_maps[len(f)] = (fixed.integers(64, size=len(f), dtype=np.int32),
                                          fixed.choice(np.array([-1.0, 1.0], np.float32), size=len(f)))
        buckets, signs = self._context_maps[len(f)]
        sketch = np.bincount(buckets, weights=f * signs, minlength=64).astype(np.float32)
        sketch /= max(np.linalg.norm(sketch), 1e-8)
        return np.r_[sketch, error, float(perspective == "first_person")]

    def new_group(self, command=None, *, record=True):
        """One independent intervention: its held input and neutral release share this ID."""
        group = self._next_group
        self._next_group += 1
        if record:
            self.group_commands[group] = None if command is None else int(command)
            self.group_steps[group] = 0
            self.group_priority[group] = float(self.rng.random())
        return group

    def prune_group_metadata(self, protected=()):
        retained = set(self.groups)
        retained.update(map(int, protected))
        for name in ("group_commands", "group_steps", "group_priority", "effect_windows"):
            metadata = getattr(self, name)
            for group in list(metadata):
                if group not in retained:
                    del metadata[group]

    def _effects(self, horizon, release):
        """Observed press-and-release endpoints, with one example per intervention.

        A release after movement is not a neutral control experiment. Keep the
        original command identity even if reservoir replacement removes its press.
        Only complete, continuous observed sequences establish an endpoint.
        """
        key = (max(1, int(horizon)), max(0, int(release)))
        if key in self._effect_cache:
            return self._effect_cache[key]
        hold, released = key
        length = hold + released
        width = self.commands.shape[1]
        design_width = 3 * width + 3
        if not self.x:
            result = (np.empty((0, design_width)), np.empty((0, 2)),
                      np.empty((0, 67)), np.empty(0, np.int64))
        else:
            x, y, contexts, groups = map(np.asarray, (self.x, self.y, self.contexts, self.groups))
            ordinals = np.asarray(self.ordinals)
            ordered = np.lexsort((ordinals, groups))
            boundaries = np.r_[0, np.flatnonzero(np.diff(groups[ordered])) + 1, len(ordered)]
            # Raw goal traces have no terminal-still certificate. Their first
            # hold+release frames cannot be mixed with settled field outcomes.
            beginnings = np.empty(0, np.int64) if self.field_mode else boundaries[:-1][np.diff(boundaries) >= length]
            beginnings = np.array([begin for begin in beginnings
                                   if int(groups[ordered[begin]]) not in self.effect_windows], np.int64)
            rows = ordered[beginnings[:, None] + np.arange(length)]
            owners = groups[rows[:, 0]]
            commands = np.array([self.group_commands.get(int(g)) for g in owners], object)
            known = np.fromiter((k is not None for k in commands), dtype=bool)
            rows, owners = rows[known], owners[known]
            commands = commands[known].astype(np.int64)
            inputs = x[rows, 1:1 + width]
            valid = np.all(ordinals[rows] == np.arange(length), axis=1)
            valid &= np.all(np.abs(inputs[:, :hold] - self.commands[commands, None]) < 1e-8, axis=(1, 2))
            if released:
                valid &= np.all(np.abs(inputs[:, hold:]) < 1e-8, axis=(1, 2))
            valid &= np.all(np.abs(contexts[rows[:, :-1], 64:66] + y[rows[:, :-1]] -
                                    contexts[rows[:, 1:], 64:66]) < 1e-8, axis=(1, 2))
            rows, owners = rows[valid], owners[valid]
            starts = rows[:, 0]
            effects = contexts[rows[:, -1], 64:66] + y[rows[:, -1]] - contexts[starts, 64:66]
            result = (x[starts], effects, contexts[starts], owners)
            direct = np.array([row for row in ordered if self.effect_windows.get(int(groups[row])) == key], np.int64)
            if len(direct):
                result = tuple(np.concatenate([a, b], axis=0) for a, b in
                               zip(result, (x[direct], y[direct], contexts[direct], groups[direct])))
        self._effect_cache[key] = result
        return result

    def _command_estimates(self, velocity, context, horizon, release, exclude_group=None):
        x, y, contexts, groups = self._effects(horizon, release)
        distance = 4 * (1 - np.clip(contexts[:, :64] @ context[:64], -1, 1))
        distance += 3 * np.sum((contexts[:, 64:66] - context[64:66]) ** 2, axis=1)
        distance += 20 * np.abs(contexts[:, -1] - context[-1])
        # The observer calls motion below .004/frame quiet. A fresh zero-motion
        # context must not borrow effects from a visibly moving starting state.
        distance += np.sum(((x[:, -2:] - velocity) / .004) ** 2, axis=1)
        nearby = np.flatnonzero((distance <= .75) & (groups != exclude_group))
        nearby = nearby[np.argsort(distance[nearby])[:192]]
        outcomes = [[] for _ in self.actions]
        spatial_variance = [[] for _ in self.actions]
        for group in np.unique(groups[nearby]):
            rows = nearby[groups[nearby] == group]
            command = self.group_commands.get(int(group))
            if command is None:
                continue
            weights = np.exp(-distance[rows])
            effect = np.average(y[rows], axis=0, weights=weights)
            outcomes[command].append(effect)
            spatial_variance[command].append(np.average(np.sum((y[rows] - effect) ** 2, axis=1), weights=weights))
        coverage = np.asarray([len(values) for values in outcomes])
        delta = np.zeros((len(self.actions), 2))
        uncertainty = np.zeros(len(self.actions))
        for command in np.flatnonzero(coverage):
            values = np.asarray(outcomes[command])
            delta[command] = values.mean(axis=0)
            if len(values) >= 2:
                # Each intervention contributes once. Predictive dispersion includes
                # variation between interventions and unresolved spatial variation;
                # repeated pixels cannot make an uncertain controller look certain.
                between = np.var(values, axis=0, ddof=1).sum()
                uncertainty[command] = np.sqrt(between * (1 + 1 / len(values))
                                               + np.mean(spatial_variance[command]) + (1 / 320) ** 2)
        return delta, uncertainty, coverage, len(nearby), len(x)

    def choose(self, error, velocity, context, stalled, horizon=3, release=3):
        delta, uncertainty, coverage, local_samples, endpoint_samples = self._command_estimates(
            velocity, context, horizon, release)
        candidates = np.arange(len(self.actions) if stalled >= 3 else self.n_move)
        replicated = coverage >= 2
        has_neutral = bool(replicated[0])
        gain = np.linalg.norm(error + delta[0]) - np.linalg.norm(error[None] + delta, axis=1)
        effect_uncertainty = np.sqrt(uncertainty ** 2 + uncertainty[0] ** 2)
        effect_uncertainty[0] = 0
        # Choosing a bounded experiment concerns its expected effect. Variation
        # of individual outcomes does not disappear even after that mean is learned.
        mean_uncertainty = np.sqrt(uncertainty ** 2 / np.maximum(coverage, 1)
                                   + uncertainty[0] ** 2 / max(coverage[0], 1))
        mean_uncertainty[0] = 0
        # An unobserved direction remains an experiment. Geometric controller
        # axes alone do not identify its effect in an unfamiliar physical world.
        axis_futile = (has_neutral and self.n_move < len(self.actions)
                       and np.all(replicated[1:self.n_move])
                       and np.max(gain[1:self.n_move] + mean_uncertainty[1:self.n_move]) <= .008)
        if axis_futile:
            candidates = np.arange(len(self.actions))
        known = candidates[replicated[candidates]] if has_neutral else np.empty(0, np.int64)
        score = gain - mean_uncertainty
        best = int(known[np.argmax(score[known])]) if len(known) else 0
        drift_trial = self.rng.random() < .06
        explore = not drift_trial and (not len(known) or best == 0 or score[best] <= 0
                                      or (axis_futile and best < self.n_move)
                                      or self.rng.random() < (.25 if stalled < 3 else .5))
        if drift_trial or (not has_neutral and (self.attempts[0] == 0 or self.rng.random() < .2)):
            k = 0
        elif explore:
            moving = candidates[candidates != 0]
            unreplicated = moving[~replicated[moving]]
            if len(unreplicated):
                moving = unreplicated
            if len(moving):
                failure_rate = self.failures[moving] / np.maximum(self.attempts[moving], 1)
                probability = 1 / ((1 + coverage[moving]) * (1 + failure_rate))
                k = int(self.rng.choice(moving, p=probability / probability.sum()))
            else:
                k = 0
        else:
            k = best
        meta = {"explore": bool(explore), "drift_trial": bool(drift_trial),
                "samples": len(self.x), "local_samples": local_samples,
                "local_interventions": int(coverage.sum()), "command_interventions": int(coverage[k]),
                "neutral_interventions": int(coverage[0]), "endpoint_samples": endpoint_samples,
                "horizon": int(horizon), "release": int(release), "axis_futile": bool(axis_futile)}
        if has_neutral and replicated[k]:
            meta.update(gain_over_neutral=float(gain[k]), uncertainty=float(effect_uncertainty[k]),
                        mean_uncertainty=float(mean_uncertainty[k]))
        return k, meta

    def add_effect(self, command, feat, error, delta, velocity, *, horizon, release, perspective="third_person"):
        """One press followed by neutral until still, observed at several world points."""
        error, delta, velocity = map(np.asarray, (error, delta, velocity))
        if error.shape != delta.shape or velocity.shape != error.shape or error.ndim != 2 or error.shape[1] != 2:
            raise ValueError("field effects require matching (points, 2) error, displacement and velocity")
        valid = np.isfinite(error).all(1) & np.isfinite(delta).all(1) & np.isfinite(velocity).all(1)
        if not valid.any():
            return None
        self.field_mode = True
        self._effect_cache.clear()
        group = self.new_group(command=int(command))
        self.effect_windows[group] = (int(horizon), int(release))
        for point in np.flatnonzero(valid):
            self.add(self.design(error[point], velocity[point])[command], delta[point],
                     self.context(feat, error[point], perspective), group=group)
        # add_effect is a complete batch: no later row can revive a rejected
        # field group. Its rejection marker is needed only until this point.
        self.prune_group_metadata()
        return group

    def add(self, x, delta, context, *, group):
        group = int(group)
        ordinal = self.group_steps.get(group, 0)
        self.group_steps[group] = ordinal + 1
        if not np.isfinite(delta).all() or (group not in self.effect_windows and np.linalg.norm(delta) > 0.45):
            return
        self._next_group = max(self._next_group, group + 1)
        if group in self.group_commands and self.group_commands[group] is None:
            matches = np.flatnonzero(np.all(np.isclose(self.commands, x[1:1 + self.commands.shape[1]]), axis=1))
            if len(matches) == 1:
                self.group_commands[group] = int(matches[0])
        self._effect_cache.clear()
        self.transitions += 1
        if group not in self.group_priority:
            self.group_priority[group] = float(self.rng.random())
        priority = self.group_priority[group]
        if priority < 0:
            return
        if len(self.x) >= self.capacity:
            # Sampling individual frames eventually erases every complete motor
            # experiment. One random priority belongs to the whole intervention;
            # its press and release are retained or removed together.
            retained = set(self.groups) | {group}
            victim = min(retained, key=lambda g: self.group_priority[g])
            keep = [i for i, g in enumerate(self.groups) if g != victim]
            for name in ("x", "y", "contexts", "groups", "ordinals"):
                values = getattr(self, name)
                setattr(self, name, [values[i] for i in keep])
            self.group_priority[victim] = -1.0
            if victim == group:
                return
        self.x.append(x)
        self.y.append(delta)
        self.contexts.append(context)
        self.groups.append(group)
        self.ordinals.append(ordinal)

    def discard_groups(self, groups):
        """Retract prefixes whose later visual evidence invalidated their correspondence."""
        rejected = set(map(int, groups))
        keep = [i for i, group in enumerate(self.groups) if group not in rejected]
        removed = len(self.groups) - len(keep)
        if removed:
            for name in ("x", "y", "contexts", "groups", "ordinals"):
                values = getattr(self, name)
                setattr(self, name, [values[i] for i in keep])
        for group in rejected:
            self.group_commands.pop(group, None)
            self.group_steps.pop(group, None)
            self.group_priority.pop(group, None)
            self.effect_windows.pop(group, None)
        self._effect_cache.clear()
        return removed

    def save(self, *, extra=None):
        temporary = self.path.with_suffix('.tmp.npz')
        retained = set(self.groups)
        np.savez_compressed(
            temporary,
            actions=self.actions,
            context_encoding=np.asarray(self.CONTEXT_ENCODING),
            groups=np.asarray(self.groups, np.int64),
            ordinals=np.asarray(self.ordinals, np.int64),
            group_commands=np.asarray([(g, k) for g, k in self.group_commands.items()
                                       if k is not None and g in retained], np.int64).reshape(-1, 2),
            group_priority=np.asarray([(g, self.group_priority[g]) for g in retained], float).reshape(-1, 2),
            effect_windows=np.asarray([(g, *window) for g, window in self.effect_windows.items()
                                       if g in retained], np.int64).reshape(-1, 3),
            effect_policy=np.asarray(self.EFFECT_POLICY),
            next_group=self._next_group,
            transitions=self.transitions,
            x=np.asarray(self.x),
            y=np.asarray(self.y),
            contexts=np.asarray(self.contexts),
            attempts=self.attempts,
            failures=self.failures,
            **(extra or {}),
        )
        temporary.replace(self.path)


class VisibleControl:
    def __init__(self, space, n, mind, out, *, seed=0, pulse=3, settle=3, refresh=100,
                 embodiment=False, device=None, body_image_size=512):
        self.space, self.n, self.mind = space, n, mind
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.memory = ResponseMemory(space, self.out / "responses.npz", seed)
        self.pulse, self.settle, self.refresh = pulse, settle, refresh
        self.trackers = [ScreenLandmarkTracker(max_width=320) for _ in range(n)]
        self.bodies = []
        if embodiment:
            from agent.embodiment import Embodiment
            from agent.segmentation import OnlineSegmentTracker
            segmenter = OnlineSegmentTracker(device=device, image_size=body_image_size)
            self.bodies = [Embodiment(space, segmenter if i == 0 else segmenter.fork(), seed=seed+i)
                           for i in range(n)]
        self.fields = []
        if self.bodies:
            from agent.transport import FieldObserver
            self.fields = [FieldObserver(space, self.memory, pulse=self.pulse, release=max(self.settle, 5))
                           for _ in range(n)]
        self.targets = [None] * n
        self.anchors = [None] * n
        self.intent_objectives = [None] * n
        self.readings = [None] * n
        self.trials = [None] * n
        self.pulse_until = np.zeros(n, np.int64)
        self.pulse_actions = np.zeros((n, space.n_heads), np.int64)
        self.goal_groups = [[] for _ in range(n)]
        self.goal_records = [None] * n
        self.target_records = []
        self.stalled = np.zeros(n, np.int64)
        self.unobserved = np.zeros(n, np.int64)
        self.rejected = np.zeros(n, np.int64)
        self.fixed_evidence = [[] for _ in range(n)]
        if self.memory.path.exists():
            with np.load(self.memory.path) as z:
                if all(key in z for key in ('target_metadata', 'target_boxes', 'target_patches')):
                    metadata = json.loads(str(z['target_metadata'].item()))
                    if len(metadata) != len(z['target_boxes']) or len(metadata) != len(z['target_patches']):
                        raise ValueError('target provenance is incomplete; use a fresh response memory')
                    self.target_records = [dict(box=box.copy(), patch=patch.copy(),
                                                groups=list(map(int, meta['groups'])),
                                                motions=[np.asarray(m) for m in meta['motions']])
                                           for box, patch, meta in zip(z['target_boxes'], z['target_patches'], metadata)]
        covered = {group for record in self.target_records for group in record['groups']}
        covered.update(self.memory.effect_windows)
        if not set(self.memory.groups).issubset(covered):
            raise ValueError('saved responses lack target provenance needed for retraction; use a fresh response memory')
        self._prune_provenance()
        self.fixed_patches = []
        mask_path = self.out / 'screen_fixed.npz'
        if mask_path.exists():
            with np.load(mask_path) as z:
                self.fixed_patches = list(zip(z['boxes'], z['patches']))
        self.last_request = np.full(n, -10000, np.int64)
        self.last_visible = np.zeros(n, np.int64)
        self.observation_probe = [None] * n
        self.history = [deque(maxlen=256) for _ in range(n)]
        self.lessons = [deque(maxlen=6) for _ in range(n)]
        self.velocity = np.zeros((n, 2))
        self.previous_error = [None] * n
        self.previous_features = None
        self.executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="visible-mind"
        )
        self.pending = None
        self.step = 0
        self.stats = dict(targets=0, trials=0, lost=0, rejected_stale=0, observation_probes=0)
        self.log = (self.out / "attempts.jsonl").open("a", encoding="utf-8")
        self.film = None

    @staticmethod
    def _error(reading, target):
        if target is None or not target.get('waypoint_valid', True):
            return None
        if reading is None or reading.lost or reading.confidence < 0.3:
            return None
        if target["perspective"] == "first_person":
            body = np.asarray(target["avatar_point"])
        else:
            if reading.avatar_xy is None or reading.avatar_confidence < 0.3:
                return None
            body = np.asarray(reading.avatar_xy)
        return np.asarray(reading.xy) - body

    def _body_reading(self, i, reading):
        if not self.bodies:
            return reading
        body = self.bodies[i]
        point, box = body.position()
        return replace(reading, avatar_xy=point, avatar_bbox=box, avatar_confidence=body.confidence)

    def _write(self, row):
        self.log.write(json.dumps({"step": self.step, **row}) + "\n")
        self.log.flush()

    @staticmethod
    def _appearance(frame, box):
        h, w = frame.shape[:2]
        lo = np.maximum(0, np.floor(np.asarray(box[:2]) * [w, h]).astype(int))
        hi = np.minimum([w, h], np.ceil(np.asarray(box[2:]) * [w, h]).astype(int))
        return cv2.resize(cv2.cvtColor(frame[lo[1]:hi[1], lo[0]:hi[0]], cv2.COLOR_RGB2GRAY), (24, 24))

    def _prune_provenance(self):
        retained = set(self.memory.groups)
        active_groups = [trial['group'] for trial in self.trials if trial is not None]
        retained.update(active_groups)
        self.memory.prune_group_metadata(protected=active_groups)
        active = {id(record) for record in self.goal_records if record is not None}
        for record in self.target_records:
            record['groups'][:] = [group for group in record['groups'] if group in retained]
            record['motions'][:] = record['motions'][-8:]
        self.target_records[:] = [record for record in self.target_records
                                  if record['groups'] or id(record) in active]

    def _target_record(self, frame, box):
        """Retraction follows observed patch identity across intentions, never goal text."""
        self._prune_provenance()
        box = np.asarray(box, float)
        patch = self._appearance(frame, box)
        for record in self.target_records:
            if (np.max(np.abs(record['box'] - box)) <= 1 / 320
                    and np.abs(record['patch'].astype(float) - patch).mean() < 6):
                return record
        record = dict(box=box.copy(), patch=patch, groups=[], motions=[])
        self.target_records.append(record)
        return record

    def _exclusions(self, frame):
        mask = np.zeros((90, 160), np.uint8)
        for box, patch in self.fixed_patches:
            current = self._appearance(frame, box)
            # Exclusion belongs to an observed appearance at this screen position,
            # not permanently to a region which another scene could use for terrain.
            if np.mean(np.abs(current.astype(float) - patch)) < 8:
                lo = np.maximum(0, np.floor(box[:2] * [160, 90]).astype(int) - 1)
                hi = np.minimum([160, 90], np.ceil(box[2:] * [160, 90]).astype(int) + 1)
                mask[lo[1]:hi[1], lo[0]:hi[0]] = 1
        return mask

    def _fixed_target(self, target, frame):
        if target.get('target_point') is None:
            return False
        x, y = np.clip(np.rint(np.asarray(target['target_point']) * [159, 89]).astype(int), [0, 0], [159, 89])
        return bool(self._exclusions(frame)[y, x])

    def observe(self, frames, feats, acted=None, flags=None):
        self.step += 1
        for i, frame in enumerate(frames):
            broken = bool(
                flags is not None
                and int(flags[i]) & (FLAG_BLACK | FLAG_CUT | FLAG_RESTART)
            )
            self.history[i].append((self.step, frame.copy(), broken))
            if broken:
                self.pulse_until[i] = 0
            if self.anchors[i] is not None:
                self.anchors[i].observe(frame, broken=broken)
            if self.bodies:
                was_confirmed = self.bodies[i].confirmed
                self.bodies[i].observe(frame, acted[i] if acted is not None else None, broken=broken)
                if self.bodies[i].confirmed != was_confirmed:
                    self._write({'instance': i, 'embodiment': self.bodies[i].diagnostics,
                                 'body_visible': not self.bodies[i].lost})
                body = self.bodies[i]
                point, _ = body.position()
                mask = body.observation.mask if point is not None else None
                if self.targets[i] is not None and self.targets[i]['perspective'] == 'first_person':
                    point = self.targets[i]['avatar_point']
                    mask = None
                self.fields[i].observe(frame, feats[i], acted[i] if acted is not None else None,
                                       point, mask, broken=broken)
            if self.targets[i] is None:
                continue
            prior_error = self._error(self.readings[i], self.targets[i])
            prior_reading = self.readings[i]
            was_visible = prior_error is not None
            reading = self._body_reading(i, self.trackers[i].update(frame, broken=broken))
            self.readings[i] = reading
            error = self._error(reading, self.targets[i])
            trial = self.trials[i]
            executed = False
            if trial is not None and acted is not None:
                expected = self.memory.actions[trial["command"]] if trial["age"] < self.pulse else self.space.neutral()
                executed = np.array_equal(acted[i], expected)
                if executed and not trial.get("issued", False):
                    self.memory.attempts[trial["command"]] += 1
                    trial["issued"] = True
                    self._write({'instance': i, 'intervention_started': trial['group'],
                                 'command': trial['command'], 'prediction': trial['prediction']})
            if error is None:
                if trial is not None and trial.get("issued", False) and executed:
                    # Contact can occlude the destination. Ask for visual reassessment;
                    # disappearance close to it is neither success nor evidence of a bad input.
                    possible_contact = prior_error is not None and np.linalg.norm(prior_error) < 0.06
                    self.memory.failures[trial["command"]] += int(not possible_contact)
                    self.unobserved[i] += 1
                    self._write({"instance": i, "lost_trial": int(trial["command"]),
                                 "group": trial['group'], "observed_prefix": trial['observed'],
                                 "executed_steps": trial["age"] + 1, "possible_contact": bool(possible_contact)})
                self.trials[i] = None
                self.stats["lost"] += int(was_visible)
                self.readings[i] = None
                self.previous_error[i] = None
                continue
            if executed and prior_error is not None and self.previous_features is not None:
                command = trial['command'] if trial['age'] < self.pulse else 0
                context = self.memory.context(self.previous_features[i], prior_error,
                                              self.targets[i]['perspective'])
                design = self.memory.design(prior_error, self.velocity[i])[command]
                # Retain actual observed transitions even if this same movement
                # later carries the landmark out of sight. Keeping only settled
                # endpoints selects for actions which leave the view unchanged.
                if not self.fields:
                    self.memory.add(design, error - prior_error, context, group=trial['group'])
                trial['observed'] += 1
            if self.previous_error[i] is not None:
                self.velocity[i] = 0.6 * self.velocity[i] + 0.4 * (
                    error - self.previous_error[i]
                )
            self.previous_error[i] = error
            if trial is None or acted is None:
                continue
            expected = (
                self.memory.actions[trial["command"]]
                if trial["age"] < self.pulse
                else self.space.neutral()
            )
            if not np.array_equal(acted[i], expected):
                self.trials[i] = (
                    None  # never learn an intervention which was not executed
                )
                continue
            trial["age"] += 1
            released = trial["age"] - self.pulse
            if released > 0:
                # Observe the consequence after it settles, not a jump's transient apex
                # or an automatic camera movement still in flight after input release.
                error_speed = np.linalg.norm(error - prior_error) if prior_error is not None else np.inf
                body_speed = 0.0
                if reading.avatar_xy is not None:
                    body_speed = np.linalg.norm(np.asarray(reading.avatar_xy) - prior_reading.avatar_xy) \
                        if prior_reading is not None and prior_reading.avatar_xy is not None else np.inf
                stable = error_speed < 0.004 and body_speed < 0.004
                trial["stable"] = trial.get("stable", 0) + 1 if stable else 0
            settled = released >= self.settle and trial.get("stable", 0) >= 5
            if released >= 24 and not settled:
                self.memory.failures[trial["command"]] += 1
                self.unobserved[i] += 1
                self._write({"instance": i, "unsettled_trial": int(trial["command"]),
                             "group": trial['group'], "observed_prefix": trial['observed'],
                             "executed_steps": trial["age"]})
                self.trials[i] = None
                continue
            if settled:
                background = background_motion(trial['frame'], frame,
                                               [trial['body_box'], reading.avatar_bbox,
                                                trial['target_box'], reading.bbox])
                target_motion = np.linalg.norm(np.asarray(reading.xy) - trial['target_xy'])
                old_box, new_box = trial['target_box'], np.asarray(reading.bbox)
                scale_change = abs(np.log(max(np.prod(new_box[2:] - new_box[:2]), 1e-8) /
                                          max(np.prod(old_box[2:] - old_box[:2]), 1e-8)))
                if trial['command'] and background.valid and target_motion < 0.003 and scale_change < 0.015:
                    # An overlay stays fixed while the world moves. Do not teach
                    # locomotion from moving the avatar relative to interface art.
                    signature = np.asarray(background.affine_motion)
                    independent = any(abs(np.dot(signature, old)) < 0.9 *
                                      np.linalg.norm(signature) * np.linalg.norm(old)
                                      for old in self.fixed_evidence[i])
                    self.fixed_evidence[i].append(signature)
                    del self.fixed_evidence[i][:-8]
                    self._write({'instance': i, 'screen_fixed_trial': trial['command'],
                                 'background_motion': background.affine_motion,
                                 'background_inliers': background.inliers, 'target_motion': float(target_motion)})
                    if independent:
                        self.memory.discard_groups(self.goal_groups[i])
                        self.fixed_patches.append((new_box.copy(), self._appearance(frame, new_box)))
                        self.fixed_patches = self.fixed_patches[-32:]
                        self.readings[i] = None
                        self.rejected[i] += 1
                        self.trackers[i].target.fail()
                    self.trials[i] = None
                    continue
                gain = float(np.linalg.norm(trial["error"]) - np.linalg.norm(error))
                prediction = trial["prediction"]
                purposeful = (trial["command"] != 0 and not prediction.get("explore", True)
                              and prediction.get("gain_over_neutral", 0) > 0.008)
                if gain > 0.008 and trial["command"] != 0:
                    self.stalled[i] = 0
                elif purposeful:
                    self.stalled[i] += 1
                self.stats["trials"] += 1
                row = {
                    "instance": i,
                    "group": trial['group'],
                    "observed_prefix": trial['observed'],
                    "goal": self.targets[i]["goal"],
                    "action": self.space.describe(
                        expected
                        if trial["command"] == 0
                        else self.memory.actions[trial["command"]]
                    ),
                    "gain": gain,
                    "error_before": trial["error"].tolist(),
                    "error_after": error.tolist(),
                    "settle_steps": released,
                    "purposeful": purposeful,
                    **trial["prediction"],
                }
                self.lessons[i].append(row)
                self._write(row)
                self.trials[i] = None
        self.previous_features = np.asarray(feats).copy()

    def act(self, frames, feats):
        # Results refer to an older frame: replay the actual intervening images before using its coordinates.
        if (self.pending is not None and self.pending[2].done()
                and self.trials[self.pending[0]] is None):
            i, source_step, future = self.pending
            self.pending = None
            try:
                target = future.result()
            except Exception as exc:
                self._write({"instance": i, "mind_error": str(exc)[:200]})
                target = None
            history = list(self.history[i])
            source = next((f for t, f, b in history if t == source_step), None)
            if target is not None and source is not None:
                if self._fixed_target(target, source):
                    self._write({'instance': i, 'rejected_screen_fixed': target['goal']})
                    self.rejected[i] += 1
                    target = None
            if target is not None and source is not None:
                if target.get('previous_outcome') in ('completed', 'blocked', 'unsafe'):
                    # Retiring an old objective does not require recognizing its
                    # successor in the same observation.
                    self.anchors[i] = None
                    self.intent_objectives[i] = None
                if self.bodies and self.anchors[i] is None:
                    identity = target.get('objective_anchor')
                    if identity is not None:
                        from agent.objective import ObjectiveAnchor
                        anchor = ObjectiveAnchor()
                        masks, quality = self.bodies[i].segmenter.candidates(source, identity['point'])
                        support = masks[int(np.argmax(quality))] if len(masks) else None
                        if anchor.initialize(source, identity['box'], identity['point'], mask=support):
                            for t, f, broken in history:
                                if t > source_step:
                                    anchor.observe(f, broken=broken)
                            self.anchors[i] = anchor
                            self.intent_objectives[i] = target['objective']
                tracker = self.trackers[i]
                # The body is a persistent perceptual identity, not part of a goal.
                # Keep its continuously verified correspondence instead of replacing
                # it with fresh, occasionally inaccurate language-model coordinates.
                body = tracker.avatar if not self.bodies else None
                if body is not None and (body.lost or body.confidence < 0.3):
                    body = None
                if body is not None:
                    target['perspective'] = 'third_person'
                reading = tracker.reading()
                if target['target'] is not None:
                    reading = tracker.reset(
                        source, target["target"], anchor=target["target_point"],
                        avatar_bbox=target["avatar"] if not self.bodies else None,
                        avatar_anchor=target["avatar_point"] if not self.bodies else None,
                    )
                    for t, f, broken in history:
                        if t > source_step:
                            reading = tracker.update(f, broken=broken)
                if body is not None:
                    tracker.avatar = body
                    reading = tracker.reading()
                reading = self._body_reading(i, reading)
                if not target.get('waypoint_valid', True):
                    reading = replace(reading, lost=True)
                target['objective_visible'] = self.anchors[i] is not None and self.anchors[i].visible
                if self.bodies and not self.bodies[i].lost and target['perspective'] != 'first_person':
                    target['perspective'] = 'third_person'
                self.trials[i] = None
                self.velocity[i] *= 0
                self.previous_error[i] = None
                self.targets[i], self.readings[i] = target, reading
                if self.intent_objectives[i] is None:
                    self.intent_objectives[i] = target['objective']
                else:
                    target['objective'] = self.intent_objectives[i]
                record = self._target_record(source, target['target']) if target['target'] is not None else None
                self.goal_records[i] = record
                self.goal_groups[i] = record['groups'] if record is not None else []
                self.fixed_evidence[i] = record['motions'] if record is not None else []
                valid = self._error(reading, target) is not None
                self.rejected[i] = 0 if valid else self.rejected[i] + 1
                self.stats["targets"] += 1
                self._write(
                    {
                        "instance": i,
                        "target": target,
                        "valid": self._error(reading, target) is not None,
                    }
                )
            elif target is not None:
                self.stats["rejected_stale"] += 1
        if self.pending is None:
            # With no usable waypoint, first change the view once, then observe
            # its released outcome. Repeated slow requests must neither starve
            # this experiment nor have their source view moved by another probe.
            probe_first = {
                i for i in range(self.n)
                if self.fields and self.fields[i].body is not None
                and self._error(self.readings[i], self.targets[i]) is None
                and self.step - self.last_visible[i] >= 40
                and (self.observation_probe[i] is None or
                     self.step - self.observation_probe[i][0] >= 40)
            }
            eligible = [
                i
                for i in range(self.n)
                if i not in probe_first
                and self.step - self.last_request[i] >= 20
                and (not self.fields or not self.fields[i].releasing)
                and (self.step >= self.pulse_until[i] or
                     self._error(self.readings[i], self.targets[i]) is not None)
                and (self.anchors[i] is None or self.anchors[i].visible or
                     self.step - self.last_request[i] >= self.refresh)
                and (self.targets[i] is None or not self.bodies or not self.bodies[i].lost or self.step >= 120)
                and (self.observation_probe[i] is None or
                     self.step - self.observation_probe[i][0] >= self.pulse + self.settle + 5)
                and (
                    self.targets[i] is None
                    or self._error(self.readings[i], self.targets[i]) is None
                    or self.step - self.last_request[i] >= self.refresh
                )
            ]
            if eligible:
                i = min(eligible, key=lambda j: self.last_request[j])
                self.last_request[i] = self.step
                body_reading = self._body_reading(i, self.trackers[i].reading())
                avatar_hint = None
                if self.targets[i] is not None and self.targets[i]['perspective'] == 'first_person':
                    avatar_hint = dict(avatar=None, avatar_point=self.targets[i]['avatar_point'],
                                       perspective='first_person')
                elif body_reading.avatar_xy is not None and body_reading.avatar_confidence >= 0.3:
                    avatar_hint = dict(avatar=body_reading.avatar_bbox,
                                       avatar_point=body_reading.avatar_xy, perspective='third_person')
                objective_hint = None
                if self.anchors[i] is not None and self.anchors[i].visible:
                    identity = self.anchors[i].reading()
                    objective_hint = dict(box=identity.bbox, point=identity.xy)
                future = self.executor.submit(
                    self.mind.choose,
                    frames[i].copy(),
                    previous=self.targets[i],
                    exclusions=self._exclusions(frames[i]),
                    avatar_hint=avatar_hint,
                    **({'body_observer': True, 'need_anchor': self.anchors[i] is None,
                        'objective_hint': objective_hint} if self.bodies else {}),
                    feedback={
                        "objective_visible": self.anchors[i].visible if self.anchors[i] is not None else None,
                        "stalled_trials": int(self.stalled[i]),
                        "unobserved_trials": int(self.unobserved[i]),
                        "consecutive_untrackable_targets": int(self.rejected[i]),
                        "tracking_valid": self.targets[i] is not None and
                            self._error(self.readings[i], self.targets[i]) is not None,
                        "recent_attempts": list(self.lessons[i]),
                    },
                )
                self.pending = (i, self.step, future)
        actions = np.zeros((self.n, self.space.n_heads), np.int64)
        for i, target in enumerate(self.targets):
            # Semantic replacement cannot overwrite an already issued press.
            if self.step < self.pulse_until[i]:
                actions[i] = self.pulse_actions[i]
                continue
            if self.fields and self.fields[i].releasing:
                continue
            if self.bodies and self.bodies[i].lost and (target is None or target['perspective'] != 'first_person'):
                actions[i] = self.bodies[i].probe()
                continue
            error = self._error(self.readings[i], target) if target else None
            if error is None:
                # A failed semantic observation must not turn into an absorbing wait
                # policy. Change the view with bounded, uncredited controller probes.
                # If geometry remains unavailable, also test isolated non-axis inputs
                # (e.g. an unfamiliar menu may require an undiscovered button).
                missing = self.step - self.last_visible[i]
                probe = self.observation_probe[i]
                awaiting_observation = self.pending is not None and self.pending[0] == i
                geometry_available = bool(self.fields) and self.fields[i].body is not None
                if (missing >= 40 and not awaiting_observation
                        and (probe is None or self.step - probe[0] >= 40)):
                    candidates = np.arange(1, self.memory.n_move)
                    if missing >= 200 and not geometry_available:
                        isolated = np.flatnonzero(np.count_nonzero(self.memory.actions, axis=1) == 1)
                        candidates = np.unique(np.r_[candidates, isolated])
                    if len(candidates):
                        k = int(self.memory.rng.choice(candidates))
                        probe = (self.step, k)
                        self.observation_probe[i] = probe
                        self.pulse_until[i] = self.step + self.pulse
                        self.pulse_actions[i] = self.memory.actions[k]
                        self.stats['observation_probes'] += 1
                        self._write({'instance': i, 'observation_probe': k,
                                     'action': self.space.describe(self.memory.actions[k]),
                                     'missing_steps': int(missing)})
                if probe is not None and self.step - probe[0] < self.pulse:
                    actions[i] = self.memory.actions[probe[1]]
                continue
            self.last_visible[i] = self.step
            self.observation_probe[i] = None
            trial = self.trials[i]
            if trial is None:
                self._prune_provenance()
                context = self.memory.context(feats[i], error, target["perspective"])
                velocity = self.fields[i].velocity_at(self.readings[i].xy) if self.fields else self.velocity[i]
                k, prediction = self.memory.choose(
                    error, velocity, context, self.stalled[i], horizon=self.pulse,
                    release=max(self.settle, 5),
                )
                trial = dict(
                    command=k,
                    group=self.memory.new_group(command=k, record=not self.fields),
                    error=error.copy(),
                    age=0,
                    observed=0,
                    issued=False,
                    stable=0,
                    prediction=prediction,
                    frame=frames[i].copy(),
                    body_box=self.readings[i].avatar_bbox,
                    target_xy=np.asarray(self.readings[i].xy),
                    target_box=np.asarray(self.readings[i].bbox),
                )
                self.trials[i] = trial
                self.goal_groups[i].append(trial['group'])
            if trial["age"] < self.pulse:
                actions[i] = self.memory.actions[trial["command"]]
                if trial['age'] == 0:
                    self.pulse_until[i] = self.step + self.pulse
                    self.pulse_actions[i] = actions[i]
        if self.step % 3 == 0:
            tiles = []
            for i, frame in enumerate(frames):
                tile = cv2.resize(frame, (640, 360))
                reading = self._body_reading(i, self.trackers[i].reading()) if self.bodies else self.readings[i]
                if reading is not None and not reading.lost:
                    for point, color in ((reading.xy, (0, 255, 0)), (reading.avatar_xy, (255, 0, 0))):
                        if point is not None:
                            cv2.circle(tile, tuple(np.rint(np.asarray(point) * [640, 360]).astype(int)), 5, color, 2)
                title = self.targets[i]['goal'][:75] if self.targets[i] else 'Observing'
                cv2.putText(tile, title, (8, 340), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                tiles.append(tile)
            canvas = np.concatenate(tiles, axis=1)
            if self.film is None:
                self.film = cv2.VideoWriter(str(self.out / 'play.mp4'), cv2.VideoWriter_fourcc(*'mp4v'),
                                           10 / 3, (canvas.shape[1], canvas.shape[0]))
            self.film.write(cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
        return actions

    def save(self):
        self._prune_provenance()
        self.memory.save(extra=dict(
            target_boxes=np.asarray([r['box'] for r in self.target_records]).reshape(-1, 4),
            target_patches=np.asarray([r['patch'] for r in self.target_records], np.uint8).reshape(-1, 24, 24),
            target_metadata=np.asarray(json.dumps([dict(groups=r['groups'],
                motions=[m.tolist() for m in r['motions']]) for r in self.target_records]))))
        np.savez_compressed(self.out / 'screen_fixed.npz',
                            boxes=np.asarray([box for box, patch in self.fixed_patches]),
                            patches=np.asarray([patch for box, patch in self.fixed_patches]))

    def close(self):
        self.save()
        if self.film is not None:
            self.film.release()
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.log.close()

    def summary(self):
        return {
            **self.stats,
            "response_samples": len(self.memory.x),
            "stalled": self.stalled.tolist(),
            "body": [dict(visible=not b.lost, **b.diagnostics) for b in self.bodies],
            "field": [f.summary() for f in self.fields],
            "objectives": [a.summary() if a is not None else None for a in self.anchors],
        }
