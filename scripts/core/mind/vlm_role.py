"""Bounded VLM perception that attaches names to visible concepts.

A background worker asks only whether configured concepts are present and
emits successful labels for learned memory. Rate limits, a bounded queue, and
failure swallowing keep the control loop independent of the VLM service.
"""

from __future__ import annotations

import json
import queue
import threading
import time
from pathlib import Path

import numpy as np

#: per submission the worker binds at most this many concepts, starting
#: at a round-robin cursor, so one submission stays cheap (<= 4 VLM
#: calls) while the whole concept list gets coverage across submissions.
MAX_CONCEPTS_PER_SUBMISSION = 4


def load_concepts(path) -> list[str]:
    """prompts json ({"concepts": [...]}) -> validated concept list."""

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    concepts = data.get("concepts") if isinstance(data, dict) else None
    if not isinstance(concepts, list) or not concepts:
        raise ValueError(f"{path}: needs a non-empty 'concepts' list")
    for concept in concepts:
        if not isinstance(concept, str) or not concept.strip():
            raise ValueError(f"{path}: bad concept entry {concept!r}")
    return [str(c) for c in concepts]


def parse_bind_reply(reply: str) -> bool | None:
    """Reply text -> True/False, None when the model answered neither."""

    text = str(reply).strip().upper()
    if text.startswith("YES"):
        return True
    if text.startswith("NO"):
        return False
    return None


class RealBinder:
    """The production client behind the bind duck type.

    Duck type (what Annotator requires of any binder):
        bind(frame_u8, concept: str) -> True | False | None
    where None means error, timeout, or an unparseable answer. The
    transport is imported lazily so the trainer's inert path stays inert.
    """

    PROMPT = ("Look at this game frame. Answer with exactly YES or NO: "
              "is {concept} clearly visible? ")

    #: The arrival question. Presence is not arrival: the driver's
    #: REACHED claims routinely confuse "visible in the distance" with
    #: "standing at", so the judge asks about PROXIMITY, not visibility.
    AT_PROMPT = ("Look at this game frame. Answer with exactly YES or NO: "
                 "is Mario standing right at {concept}, within a step or "
                 "two of it? If {concept} is visible but still some "
                 "distance away, the answer is NO.")

    def __init__(self, url: str, timeout_s: float = 8.0,
                 slot_id: int | None = None) -> None:
        from vlm import LlamaVLM  # lazy: torch-heavy module

        self._vlm = LlamaVLM(base_url=url, thinking=False,
                             timeout=float(timeout_s),
                             slot_id=slot_id)

    def bind(self, frame_u8: np.ndarray, concept: str) -> bool | None:
        prompt = self.PROMPT.format(concept=concept)
        try:
            reply = self._vlm.generate([frame_u8], prompt, 6)
        except Exception:
            return None
        return parse_bind_reply(reply)

    def at(self, frame_u8: np.ndarray, concept: str) -> bool | None:
        prompt = self.AT_PROMPT.format(concept=concept)
        try:
            reply = self._vlm.generate([frame_u8], prompt, 6)
        except Exception:
            return None
        return parse_bind_reply(reply)


class ArrivalJudge:
    """Async second look that gates the driver's arrival claims.

    Language proposes; the judge verifies against the claim-time frame;
    only verified claims may ground places, mint goals, or bind mission
    steps. submit() never blocks and never raises. Every judged claim is
    delivered to on_verdict(meta, verdict: bool) on the worker thread —
    the caller must hand mutations back to its own control thread. An
    unanswerable check (error/timeout/garbled reply) is counted and
    dropped: no verdict, no grounding.
    """

    def __init__(self, binder, on_verdict, log=print) -> None:
        self._binder = binder
        self._on_verdict = on_verdict
        self._log = log
        self._lock = threading.Lock()
        self._counts = {"submitted": 0, "dropped": 0, "calls": 0,
                        "yes": 0, "no": 0, "errors": 0}
        self._queue: queue.Queue = queue.Queue(maxsize=16)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        if binder is not None:
            self._thread = threading.Thread(
                target=self._work, name="mind-arrival-judge", daemon=True)
            self._thread.start()

    @property
    def inert(self) -> bool:
        return self._thread is None

    def submit(self, frame, meta: dict) -> bool:
        """Offer one claimed arrival for judgment; True iff enqueued.

        `meta` must carry 'name'; the whole dict is passed through to
        on_verdict untouched, so callers snapshot claim-time state here.
        """

        if self._thread is None or self._stop.is_set():
            return False
        # copy: pool frames are read-only views whose buffer the caller
        # may reuse before the worker gets to this item
        item = (np.array(frame, dtype=np.uint8, copy=True), dict(meta))
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            with self._lock:
                self._counts["dropped"] += 1
            return False
        with self._lock:
            self._counts["submitted"] += 1
        return True

    def _work(self) -> None:
        while not self._stop.is_set():
            try:
                frame, meta = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            with self._lock:
                self._counts["calls"] += 1
            try:
                verdict = self._binder.at(frame, str(meta.get("name", "")))
            except Exception:
                verdict = None
            if verdict is None:
                with self._lock:
                    self._counts["errors"] += 1
                continue
            with self._lock:
                self._counts["yes" if verdict else "no"] += 1
            try:
                self._on_verdict(meta, bool(verdict))
            except Exception as err:
                with self._lock:
                    self._counts["errors"] += 1
                self._log(f"arrival judge: on_verdict failed: {err!r}")

    def report(self) -> dict:
        with self._lock:
            return dict(self._counts)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10.0)


class Annotator:
    """Rate-limited async concept binding. Fully inert without a binder.

    submit() is the only surface the control loop touches, and it never
    blocks and never raises: over-rate and over-queue submissions are
    dropped and counted. The worker delivers ONLY the YES labels via
    on_labels(meta, labels); an all-NO/None result is silence, not a
    call. binder=None (cfg.vlm_url == "") or an empty concept list
    means no thread is ever started and every submit returns False.
    """

    def __init__(self, binder, concepts: list[str], period_s: float,
                 on_labels, log=print) -> None:
        self._binder = binder
        self._concepts = [str(c) for c in concepts]
        self._period_s = float(period_s)
        self._on_labels = on_labels
        self._log = log
        self._lock = threading.Lock()
        self._last: dict = {}      # env key -> last ACCEPTED submit time
        self._next_concept = 0     # round-robin cursor; worker-owned
        self._counts = {"submitted": 0, "dropped": 0, "calls": 0,
                        "yes": 0, "errors": 0}
        self._queue: queue.Queue = queue.Queue(maxsize=8)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        if binder is not None and self._concepts:
            self._thread = threading.Thread(
                target=self._work, name="mind-annotator", daemon=True)
            self._thread.start()

    @property
    def inert(self) -> bool:
        return self._thread is None

    def submit(self, frame, meta: dict, now: float | None = None) -> bool:
        """Offer one frame for annotation; True iff it was enqueued.

        `now` is a monotonic clock reading, injected for testability;
        the default is time.monotonic() (this is pacing, not logic).
        Rate limiting is per meta['env']; the timestamp advances only on
        an ACCEPTED submission, so a queue-full drop does not push the
        env's next chance further out.
        """

        if self._thread is None or self._stop.is_set():
            return False
        if now is None:
            now = time.monotonic()
        env = meta.get("env")
        with self._lock:
            last = self._last.get(env)
            if last is not None and now - last < self._period_s:
                self._counts["dropped"] += 1
                return False
        # copy: pool frames are read-only views whose buffer the caller
        # may reuse before the worker gets to this item
        item = (np.array(frame, dtype=np.uint8, copy=True), dict(meta))
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            with self._lock:
                self._counts["dropped"] += 1
            return False
        with self._lock:
            self._last[env] = now
            self._counts["submitted"] += 1
        return True

    def _work(self) -> None:
        while not self._stop.is_set():
            try:
                frame, meta = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            count = min(MAX_CONCEPTS_PER_SUBMISSION, len(self._concepts))
            start = self._next_concept
            self._next_concept = (start + count) % len(self._concepts)
            labels: list[str] = []
            for k in range(count):
                if self._stop.is_set():
                    break
                concept = self._concepts[(start + k) % len(self._concepts)]
                with self._lock:
                    self._counts["calls"] += 1
                try:
                    verdict = self._binder.bind(frame, concept)
                except Exception:
                    verdict = None
                if verdict is True:
                    labels.append(concept)
                    with self._lock:
                        self._counts["yes"] += 1
                elif verdict is not False:
                    with self._lock:
                        self._counts["errors"] += 1
            if labels:
                try:
                    self._on_labels(meta, labels)
                except Exception as err:
                    # Annotation failure is advisory and must not stop control.
                    with self._lock:
                        self._counts["errors"] += 1
                    self._log(f"annotator: on_labels failed: {err!r}")

    def report(self) -> dict:
        with self._lock:
            return dict(self._counts)

    def stop(self) -> None:
        """Stop the worker and join it.

        The join is capped: a bind stuck in the network stack releases
        at the client timeout, and the thread is a daemon regardless, so
        shutdown never hangs on the VLM.
        """

        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10.0)


__all__ = ["Annotator", "ArrivalJudge", "MAX_CONCEPTS_PER_SUBMISSION",
           "RealBinder", "load_concepts", "parse_bind_reply"]
