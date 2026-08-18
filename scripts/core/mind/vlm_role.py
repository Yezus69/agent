"""The BOUNDED reasoner: a VLM that names what it sees, nothing more.

L-7 priced this boundary: yes/no concept binds against a frame are
reliable (~0.9) while rankings are at chance, so the VLM here answers
exactly one kind of question -- "is {concept} clearly visible?" -- and
its YES answers flow out as LABELS (to graph.annotate and the
director's annotation table, wired by the trainer through on_labels).
It never ranks candidates, never chooses actions, never verifies
memory. Whether a label acquires value is decided downstream by the
director's outcome ledger (audit item 8), never here.

BOUNDED means the control loop cannot feel it: binds run on a daemon
thread behind a bounded queue (maxsize 8), submissions are rate-limited
per env on an injected monotonic clock, timeouts and unparseable
replies are swallowed and counted, and without a binder the Annotator
is fully inert -- when the VLM server is down the only observable
difference is a counter. report() is that counter column (L-30:
instruments live in their own columns; a frozen number is a bug).

Game knowledge lives in mind/prompts/sm64.json (a concept list), not in
code: these are perception binds, not routes (L-39-adjacent).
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
    where None means error/timeout/unparseable. vlm.py imports torch at
    module scope, so it is imported HERE, lazily -- tests and the
    trainer's inert path never touch it.
    """

    PROMPT = ("Look at this game frame. Answer with exactly YES or NO: "
              "is {concept} clearly visible? ")

    def __init__(self, url: str, timeout_s: float = 8.0) -> None:
        from vlm import LlamaVLM  # lazy: torch-heavy module

        self._vlm = LlamaVLM(base_url=url, thinking=False,
                             timeout=float(timeout_s))

    def bind(self, frame_u8: np.ndarray, concept: str) -> bool | None:
        prompt = self.PROMPT.format(concept=concept)
        try:
            # nonce salt + no_cache: live binds must never hit the disk
            # cache (identical requests were cache hits, Sol defect 9)
            reply = self._vlm._generate(
                [frame_u8], prompt, 6,
                salt=f"bind-{time.time_ns()}", no_cache=True)
        except Exception:
            return None
        return parse_bind_reply(reply)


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
                except Exception as err:  # counted, never raised (L-7 role
                    with self._lock:      # is advisory; the loop never dies
                        self._counts["errors"] += 1  # for a label)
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


__all__ = ["Annotator", "MAX_CONCEPTS_PER_SUBMISSION", "RealBinder",
           "load_concepts", "parse_bind_reply"]
