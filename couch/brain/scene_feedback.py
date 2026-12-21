"""Delayed language evidence for motor learning. Never hold a pad waiting for a model."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from couch.brain.scene_reader import summarize


@dataclass(frozen=True)
class Sample:
    body: int
    start: int
    end: int
    before: np.ndarray
    after: np.ndarray
    action: int
    goal: object
    passive: bool


class SceneFeedback:
    """A single in-flight batch. Insufficient evidence leaves that experience uncredited."""

    def __init__(self, reader, buttons, center, stride=2, on_result=None, observe_passive=None):
        if stride < 1:
            raise ValueError("positive sampling interval required")
        self.reader, self.buttons, self.center = reader, tuple(buttons), center
        self.stride = stride
        self.on_result = on_result
        self.observe_passive = observe_passive
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.generation = 0

    def reset(self, n):
        self.generation += 1
        self.tick = 0
        self.history = [deque(maxlen=3 * self.stride + 1) for _ in range(n)]
        self.last_passive = [None] * n
        self.passive_count = 0
        self.accepted = self.deferred = self.skipped = 0
        self.errors = 0

    def poll(self, update):
        if self.future is None or not self.future.done():
            return
        future, self.future = self.future, None
        if self.submitted != self.generation:
            return
        try:
            results = future.result()
            if len(results) != len(self.samples):
                raise ValueError("incomplete review")
        except Exception:
            self.errors += 1
            self.skipped += len(self.samples)
            return
        for sample, hypothesis in zip(self.samples, results, strict=True):
            # Hands off is evidence about passive dynamics, even if the model misreads the scene.
            if sample.passive:
                self.last_passive[sample.body] = (sample, hypothesis)
                self.passive_count += 1
                if self.observe_passive is not None:
                    self.observe_passive(sample, hypothesis)
            elif hypothesis.context == "playable":
                # Allows prediction updates only. It cannot prove causation or completion.
                update(sample.before, sample.action, sample.after, body=sample.body, goal_for_avoid=sample.goal)
                self.accepted += 1
            else:
                self.deferred += 1
            if self.on_result is not None:
                self.on_result(sample, hypothesis, self.tick - sample.end)

    def submit(self, frames, issued, valid, events, *, images=None):
        if images is None:
            images = frames
        if len(frames) != len(self.history) or len(images) != len(frames):
            raise ValueError("reset required when batch changes")
        clips, histories, samples = [], [], []
        for i, h in enumerate(self.history):
            if issued is None or not valid[i]:
                h.clear()
            if not valid[i]:
                continue
            h.append((images[i].copy(), None if issued is None else issued[i].copy()))
            event = events[i]
            if event is None:
                continue
            if self.future is not None or len(h) < h.maxlen or len(event.pads) > len(h) - 1:
                self.skipped += 1
                continue
            pads = np.stack([p for _, p in list(h)[1:]])
            if not np.array_equal(pads[-len(event.pads) :], event.pads):
                raise ValueError("unmatched intervention")
            clips.append(np.stack([h[j][0] for j in range(0, len(h), self.stride)]))
            histories.append(summarize(pads, self.center, self.buttons))
            aid, goal = event.payload
            passive = bool((event.pads[:, 0] == self.center).all() and not event.pads[:, 1:].any())
            samples.append(
                Sample(i, self.tick - len(event.pads), self.tick, event.before, frames[i].copy(), aid, goal, passive)
            )
        if samples:
            self.submitted = self.generation
            self.samples = samples
            self.future = self.executor.submit(self.reader.read, clips, histories)
        self.tick += 1

    def close(self):
        self.generation += 1
        self.executor.shutdown(wait=True, cancel_futures=True)
