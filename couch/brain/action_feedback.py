"""Align an effect learner's update to the actual issued pads and their pre-action image."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Pending:
    before: np.ndarray
    pads: np.ndarray
    payload: object
    observed: int = 0


class ActionFeedback:
    """One independent observation window per body. A gap invalidates only that body's attempt."""

    def __init__(self, n):
        self.pending = [None] * n
        self.completed = np.zeros(n, dtype=np.int64)
        self.interrupted = np.zeros(n, dtype=np.int64)

    def begin(self, body, frame, pads, payload):
        pads = np.asarray(pads)
        if pads.ndim != 2 or not len(pads) or self.pending[body] is not None:
            raise ValueError("expected a nonempty pad sequence and no pending attempt")
        self.pending[body] = Pending(frame.copy(), pads.copy(), payload)

    def observe(self, body, issued, valid):
        """Call at the next observation, before making the next decision."""
        p = self.pending[body]
        if p is None:
            return None
        if not valid or not np.array_equal(issued, p.pads[p.observed]):
            self.interrupted[body] += 1
            self.pending[body] = None
            return None
        p.observed += 1
        if p.observed != len(p.pads):
            return None
        self.completed[body] += 1
        self.pending[body] = None
        return p

    def close(self):
        for body in range(len(self.pending)):
            self.observe(body, None, False)


class EffectActor:
    """Run a held-action model with per-body objectives, retaining its trained prediction horizon."""

    def __init__(self, navigator, horizon, goals, available, *, scenes=None):
        if horizon < 1:
            raise ValueError("positive prediction horizon required")
        self.nav, self.horizon = navigator, horizon
        self.goals, self.available = goals, available
        self.scenes = scenes

    def reset(self, n):
        self.nav.reset(n)
        if self.scenes is not None:
            self.scenes.reset(n)
        self.feedback = ActionFeedback(n)
        self.last = None
        self.sent = None

    def step(self, frames, issued, *, images=None):
        """A caller combining policies supplies the last pad actually sent, including overrides."""
        valid = np.asarray(self.available(self.last, frames), dtype=bool)
        if valid.shape != (len(self.feedback.pending),) or len(frames) != len(valid):
            raise ValueError("expected one validity flag per body")
        if issued is not None and len(issued) != len(frames):
            raise ValueError("expected one previous command per body")
        events = []
        if self.scenes is not None:
            self.scenes.poll()
        for i, frame in enumerate(frames):
            event = self.feedback.observe(i, None if issued is None else issued[i], valid[i])
            events.append(event)
            if event is not None and (self.scenes is None or not self.scenes.hands_off(event)):
                aid, goal = event.payload
                self.nav.observe_frames(event.before, aid, frame, body=i, goal_for_avoid=goal)
        if self.scenes is not None:
            self.scenes.submit(frames, issued, valid, events, images=images)

        goals = self.goals(frames)
        if len(goals) != len(frames):
            raise ValueError("expected one objective per body")
        result = np.repeat(self.nav.pads_table[self.nav.center][None], len(frames), axis=0)
        for i, frame in enumerate(frames):
            if not valid[i]:
                continue
            if self.feedback.pending[i] is None:
                if goals[i] is None:
                    continue
                choice = self.nav.choose_action_for_effect(frame, goals[i], body=i)
                aid = choice["action_id"]
                pads = np.repeat(self.nav.pads_table[aid][None], self.horizon, axis=0)
                self.feedback.begin(i, frame, pads, (aid, goals[i]))
            p = self.feedback.pending[i]
            result[i] = p.pads[p.observed]
        self.last = frames.copy()
        return result

    def act(self, rgb):
        """Standalone collector path. For mixed policies call step with final issued controls."""
        frames = self.nav._to_60x80(rgb)
        self.sent = self.step(frames, self.sent)
        return self.sent.copy()
