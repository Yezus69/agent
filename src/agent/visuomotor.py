"""Learn to approach visible landmarks by interventions on the controller.

The slow mind supplies image coordinates, never actions. A trial holds one
input, releases it, and observes the target relative to the controlled body.
This cancels shared camera translation. An online, contextual response model
chooses subsequent trials; neither controller handedness nor a route is given.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import numpy as np
import cv2

from agent.landmarks import ScreenLandmarkTracker, background_motion
from agent.replay import FLAG_BLACK, FLAG_CUT, FLAG_RESTART


class ResponseMemory:
    CONTEXT_ENCODING = "spatial-countsketch-step-v2"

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
                self._next_group = max(int(z["next_group"]), max(self.groups, default=-1) + 1)
                self.transitions = int(z["transitions"])
                self.attempts = z["attempts"].copy()
                self.failures = z["failures"].copy() if "failures" in z else self.failures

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

    def new_group(self):
        """One independent intervention: its held input and neutral release share this ID."""
        group = self._next_group
        self._next_group += 1
        return group

    def choose(self, error, velocity, context, stalled, horizon=3):
        candidates = np.arange(len(self.actions) if stalled >= 3 else self.n_move)
        design = self.design(error, velocity)
        distance = np.zeros(0)
        if self.contexts:
            c = np.asarray(self.contexts)
            distance = 4 * (1 - np.clip(c[:, :64] @ context[:64], -1, 1))
            distance += 3 * np.sum((c[:, 64:66] - context[64:66]) ** 2, axis=1)
            distance += 20 * np.abs(c[:, -1] - context[-1])
        nearby = np.flatnonzero(distance <= 0.75)
        nearby = nearby[np.argsort(distance[nearby])[:192]]
        local = np.asarray(self.x)[nearby] if len(nearby) else np.empty((0, design.shape[1]))
        local_groups = np.asarray(self.groups, np.int64)[nearby]
        unique_groups, group_inverse = np.unique(local_groups, return_inverse=True)
        width = self.commands.shape[1]
        coverage = np.zeros(len(self.actions))
        if len(local):
            matched_commands, matched_rows = np.where(np.all(np.isclose(
                self.commands[:, None], local[None, :, 1:1 + width]), axis=2))
            supported = np.zeros((len(self.actions), len(unique_groups)), bool)
            supported[matched_commands, group_inverse[matched_rows]] = True
            coverage = supported.sum(axis=1)
        has_neutral = bool(len(local) and np.any(np.all(np.abs(local[:, 1:1 + width]) < 1e-8, axis=1)))
        columns = np.flatnonzero(np.any(np.abs(design[:self.n_move, :1 + width]) > 1e-8, axis=0))
        rank = np.linalg.matrix_rank(local[:, columns], tol=1e-5) if len(local) else 0
        needed_rank = np.linalg.matrix_rank(design[:self.n_move, columns], tol=1e-5)
        if len(unique_groups) < 4 or not has_neutral or rank < needed_rank:
            candidates = np.arange(self.n_move)
            # Identify passive drift and independent input effects in this local context.
            # Lost trials consume attempts; they cannot remain perpetually "untried".
            failure_rate = self.failures / np.maximum(self.attempts, 1)
            if not has_neutral and (self.attempts[0] == 0 or self.rng.random() < 0.2):
                k = 0
            else:
                moving = candidates[candidates != 0]
                if len(moving):
                    # Tracking failures modestly change observation cost, not physical
                    # danger. Every unmeasured local direction keeps a chance to run.
                    probability = 1 / ((1 + coverage[moving]) * (1 + failure_rate[moving]))
                    k = int(self.rng.choice(moving, p=probability / probability.sum()))
                else:
                    k = 0
            return k, {"explore": True, "samples": len(self.x), "local_samples": len(local),
                                 "local_interventions": len(unique_groups), "axis_rank": int(rank)}
        rows = nearby[np.argsort(distance[nearby])[:192]]
        weights = np.exp(-distance[rows])
        _, fit_groups = np.unique(np.asarray(self.groups, np.int64)[rows], return_inverse=True)
        # Adjacent observations share one intervention, not independent evidence.
        # Its frame weights sum to one; many visible transitions cannot buy confidence.
        weights /= np.bincount(fit_groups, weights=weights)[fit_groups]
        x, y = np.asarray(self.x)[rows], np.asarray(self.y)[rows]
        # Pixel velocities are orders of magnitude smaller than controller values.
        # Equal raw-coordinate ridge would erase momentum and credit drift to inputs.
        rms = np.sqrt(np.average(x ** 2, axis=0, weights=weights))
        scale = np.where(rms > 1e-8, np.maximum(rms, 1e-3), 1.0)
        x = x / scale
        query = design / scale
        # A real neutral intervention identifies passive drift; the intercept is not credited to a press.
        gram = x.T @ (weights[:, None] * x) + np.eye(x.shape[1]) * 0.08
        inverse = np.linalg.inv(gram)
        coef = inverse @ (x.T @ (weights[:, None] * y))
        horizon = max(1, int(horizon))
        delta = horizon * (query @ coef)
        residual = np.average(np.sum((y - x @ coef) ** 2, axis=1), weights=weights)
        uncertainty = horizon * np.sqrt(
            np.maximum(np.einsum("ij,jk,ik->i", query, inverse, query), 0)
            * max(residual, (1 / 320) ** 2)
        )
        gain = np.linalg.norm(error + delta[0]) - np.linalg.norm(
            error[None] + delta, axis=1
        )
        observed_commands = coverage
        known = candidates[(candidates < self.n_move) | (observed_commands[candidates] > 0)]
        score = gain - 0.15 * uncertainty
        best = int(known[np.argmax(score[known])])
        # Revisit neutral to identify passive drift. Otherwise a model which sees no
        # useful direction must ask a new causal question instead of learning to wait.
        drift_trial = self.rng.random() < 0.06
        explore = not drift_trial and (best == 0 or score[best] <= 0
                                      or self.rng.random() < (0.25 if stalled < 3 else 0.5))
        if drift_trial:
            k = 0
        elif explore:
            moving = candidates[candidates != 0]
            if len(moving):
                information = uncertainty[moving] + 0.025 / np.sqrt(1 + observed_commands[moving])
                failure_rate = self.failures[moving] / np.maximum(self.attempts[moving], 1)
                probability = np.maximum(information, 0.001) / (1 + failure_rate)
                k = int(self.rng.choice(moving, p=probability / probability.sum()))
            else:
                k = 0
        else:
            k = best
        return (
            k,
            {
                "explore": bool(explore),
                "drift_trial": bool(drift_trial),
                "gain_over_neutral": float(gain[k]),
                "uncertainty": float(uncertainty[k]),
                "samples": len(self.x),
                "local_interventions": len(np.unique(fit_groups)),
                "horizon": horizon,
            },
        )

    def add(self, x, delta, context, *, group):
        if not np.isfinite(delta).all() or np.linalg.norm(delta) > 0.45:
            return
        group = int(group)
        self._next_group = max(self._next_group, group + 1)
        self.transitions += 1
        if len(self.x) == self.capacity:
            # Preserve old contexts with reservoir replacement instead of forgetting them every few minutes.
            row = int(self.rng.integers(0, self.transitions))
            if row >= self.capacity:
                return
            self.x[row], self.y[row], self.contexts[row] = x, delta, context
            self.groups[row] = group
        else:
            self.x.append(x)
            self.y.append(delta)
            self.contexts.append(context)
            self.groups.append(group)

    def discard_groups(self, groups):
        """Retract prefixes whose later visual evidence invalidated their correspondence."""
        rejected = set(map(int, groups))
        keep = [i for i, group in enumerate(self.groups) if group not in rejected]
        removed = len(self.groups) - len(keep)
        if removed:
            for name in ("x", "y", "contexts", "groups"):
                values = getattr(self, name)
                setattr(self, name, [values[i] for i in keep])
        return removed

    def save(self, *, extra=None):
        temporary = self.path.with_suffix('.tmp.npz')
        np.savez_compressed(
            temporary,
            actions=self.actions,
            context_encoding=np.asarray(self.CONTEXT_ENCODING),
            groups=np.asarray(self.groups, np.int64),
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
    def __init__(self, space, n, mind, out, *, seed=0, pulse=3, settle=3, refresh=100):
        self.space, self.n, self.mind = space, n, mind
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.memory = ResponseMemory(space, self.out / "responses.npz", seed)
        self.pulse, self.settle, self.refresh = pulse, settle, refresh
        self.trackers = [ScreenLandmarkTracker(max_width=320) for _ in range(n)]
        self.targets = [None] * n
        self.readings = [None] * n
        self.trials = [None] * n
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
        if reading is None or reading.lost or reading.confidence < 0.3:
            return None
        if target["perspective"] == "first_person":
            body = np.asarray(target["avatar_point"])
        else:
            if reading.avatar_xy is None or reading.avatar_confidence < 0.3:
                return None
            body = np.asarray(reading.avatar_xy)
        return np.asarray(reading.xy) - body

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
        retained.update(trial['group'] for trial in self.trials if trial is not None)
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
            if self.targets[i] is None:
                continue
            prior_error = self._error(self.readings[i], self.targets[i])
            prior_reading = self.readings[i]
            was_visible = prior_error is not None
            reading = self.trackers[i].update(frame, broken=broken)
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
                self.memory.add(design, error - prior_error, context,
                                group=trial['group'])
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
                tracker = self.trackers[i]
                # The body is a persistent perceptual identity, not part of a goal.
                # Keep its continuously verified correspondence instead of replacing
                # it with fresh, occasionally inaccurate language-model coordinates.
                body = tracker.avatar
                if body is not None and (body.lost or body.confidence < 0.3):
                    body = None
                if body is not None:
                    target['perspective'] = 'third_person'
                reading = tracker.reset(
                    source,
                    target["target"],
                    anchor=target["target_point"],
                    avatar_bbox=target["avatar"],
                    avatar_anchor=target["avatar_point"],
                )
                for t, f, broken in history:
                    if t > source_step:
                        reading = tracker.update(f, broken=broken)
                if body is not None:
                    tracker.avatar = body
                    reading = tracker.reading()
                self.trials[i] = None
                self.velocity[i] *= 0
                self.previous_error[i] = None
                self.targets[i], self.readings[i] = target, reading
                record = self._target_record(source, target['target'])
                self.goal_records[i] = record
                self.goal_groups[i] = record['groups']
                self.fixed_evidence[i] = record['motions']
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
            eligible = [
                i
                for i in range(self.n)
                if self.step - self.last_request[i] >= 20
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
                body_reading = self.trackers[i].reading()
                avatar_hint = None
                if body_reading.avatar_xy is not None and body_reading.avatar_confidence >= 0.3:
                    avatar_hint = dict(avatar=body_reading.avatar_bbox,
                                       avatar_point=body_reading.avatar_xy, perspective='third_person')
                future = self.executor.submit(
                    self.mind.choose,
                    frames[i].copy(),
                    previous=self.targets[i],
                    exclusions=self._exclusions(frames[i]),
                    avatar_hint=avatar_hint,
                    feedback={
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
            error = self._error(self.readings[i], target) if target else None
            if error is None:
                # A failed semantic observation must not turn into an absorbing wait
                # policy. Change the view with bounded, uncredited controller probes.
                # If geometry remains unavailable, also test isolated non-axis inputs
                # (e.g. an unfamiliar menu may require an undiscovered button).
                missing = self.step - self.last_visible[i]
                probe = self.observation_probe[i]
                awaiting_observation = self.pending is not None and self.pending[0] == i
                if (missing >= 40 and not awaiting_observation
                        and (probe is None or self.step - probe[0] >= 40)):
                    candidates = np.arange(1, self.memory.n_move)
                    if missing >= 200:
                        isolated = np.flatnonzero(np.count_nonzero(self.memory.actions, axis=1) == 1)
                        candidates = np.unique(np.r_[candidates, isolated])
                    if len(candidates):
                        k = int(self.memory.rng.choice(candidates))
                        probe = (self.step, k)
                        self.observation_probe[i] = probe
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
                context = self.memory.context(feats[i], error, target["perspective"])
                k, prediction = self.memory.choose(
                    error, self.velocity[i], context, self.stalled[i], horizon=self.pulse
                )
                trial = dict(
                    command=k,
                    group=self.memory.new_group(),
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
        if self.step % 3 == 0:
            tiles = []
            for i, frame in enumerate(frames):
                tile = cv2.resize(frame, (640, 360))
                reading = self.readings[i]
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
        }
