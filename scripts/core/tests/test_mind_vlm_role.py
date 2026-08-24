"""VLM annotation stays asynchronous, bounded, and optional."""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import numpy as np  # noqa: E402

from mind.vlm_role import (  # noqa: E402
    Annotator, ArrivalJudge, MAX_CONCEPTS_PER_SUBMISSION, load_concepts,
    parse_bind_reply)

FRAME = np.zeros((8, 8, 3), dtype=np.uint8)
PROMPTS_JSON = REPO / "scripts" / "core" / "mind" / "prompts" / "sm64.json"


def _wait(predicate, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


class ScriptedBinder:
    """bind() answers from a concept -> True/False/None table."""

    def __init__(self, script: dict) -> None:
        self.script = script
        self.asked: list[str] = []
        self._lock = threading.Lock()

    def bind(self, frame, concept):
        assert isinstance(frame, np.ndarray) and frame.dtype == np.uint8
        with self._lock:
            self.asked.append(concept)
        return self.script.get(concept, False)


class BlockingBinder:
    """Block bind() until the test releases it."""

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()

    def bind(self, frame, concept):
        self.entered.set()
        self.release.wait(timeout=5.0)
        return False


def test_rate_limit_per_env_on_injected_clock() -> None:
    binder = ScriptedBinder({})
    labels: list = []
    ann = Annotator(binder, ["a thing"], period_s=30.0,
                    on_labels=lambda meta, ls: labels.append((meta, ls)))
    assert ann.submit(FRAME, {"env": 0}, now=100.0) is True
    assert ann.submit(FRAME, {"env": 0}, now=110.0) is False  # 10 s < 30 s
    assert ann.submit(FRAME, {"env": 1}, now=110.0) is True   # other env
    assert ann.submit(FRAME, {"env": 0}, now=129.9) is False  # still early
    assert ann.submit(FRAME, {"env": 0}, now=130.0) is True   # period over
    ann.stop()
    report = ann.report()
    assert report["submitted"] == 3
    assert report["dropped"] == 2
    print("PASS rate limit per env on injected clock")


def test_only_yes_labels_delivered_and_none_is_error() -> None:
    script = {"door": True, "star": False, "bridge": None}
    binder = ScriptedBinder(script)
    delivered: list = []
    ann = Annotator(binder, ["door", "star", "bridge"], period_s=0.0,
                    on_labels=lambda meta, ls: delivered.append((meta, ls)))
    assert ann.submit(FRAME, {"env": 0, "node": (16, 1, 0, 0, 0)}, now=1.0)
    assert _wait(lambda: ann.report()["calls"] == 3)
    assert _wait(lambda: len(delivered) == 1)
    meta, labels = delivered[0]
    assert labels == ["door"]                    # YES only, NO/None never
    assert meta["node"] == (16, 1, 0, 0, 0)      # meta travels intact
    report = ann.report()
    assert report["yes"] == 1
    assert report["errors"] == 1                 # the None verdict
    ann.stop()

    # an all-NO submission is silence: on_labels is never invoked
    binder2 = ScriptedBinder({"door": False, "star": None})
    delivered2: list = []
    ann2 = Annotator(binder2, ["door", "star"], period_s=0.0,
                     on_labels=lambda meta, ls: delivered2.append(ls))
    assert ann2.submit(FRAME, {"env": 0}, now=1.0)
    assert _wait(lambda: ann2.report()["calls"] == 2)
    ann2.stop()
    assert delivered2 == []
    assert ann2.report()["errors"] == 1
    print("PASS only YES labels delivered; None counted as error")


def test_binder_exception_is_counted_not_raised() -> None:
    class RaisingBinder:
        def bind(self, frame, concept):
            raise RuntimeError("server down")

    ann = Annotator(RaisingBinder(), ["door"], period_s=0.0,
                    on_labels=lambda meta, ls: None)
    assert ann.submit(FRAME, {"env": 0}, now=1.0)
    assert _wait(lambda: ann.report()["errors"] == 1)
    ann.stop()
    assert ann.report()["yes"] == 0
    print("PASS binder exception counted, never raised")


def test_on_labels_exception_is_counted_not_raised() -> None:
    def bad_callback(meta, labels):
        raise ValueError("consumer bug")

    logged: list[str] = []
    ann = Annotator(ScriptedBinder({"door": True}), ["door"], period_s=0.0,
                    on_labels=bad_callback, log=logged.append)
    assert ann.submit(FRAME, {"env": 0}, now=1.0)
    assert _wait(lambda: ann.report()["errors"] == 1)
    ann.stop()
    assert ann.report()["yes"] == 1
    assert logged and "on_labels" in logged[0]
    print("PASS on_labels exception counted, never raised")


def test_round_robin_covers_all_concepts() -> None:
    concepts = [f"concept-{i}" for i in range(6)]
    binder = ScriptedBinder({c: False for c in concepts})
    ann = Annotator(binder, concepts, period_s=0.0,
                    on_labels=lambda meta, ls: None)
    for k in range(3):
        assert ann.submit(FRAME, {"env": 0}, now=float(k))
    assert _wait(lambda: ann.report()["calls"] == 12)
    ann.stop()
    assert MAX_CONCEPTS_PER_SUBMISSION == 4
    expected = [concepts[i % 6] for i in range(4)] \
        + [concepts[i % 6] for i in range(4, 8)] \
        + [concepts[i % 6] for i in range(8, 12)]
    assert binder.asked == expected              # 4 per submission, rotating
    assert set(binder.asked) == set(concepts)    # full coverage over time
    print("PASS round-robin start covers all concepts")


def test_queue_overflow_drops() -> None:
    binder = BlockingBinder()
    ann = Annotator(binder, ["door"], period_s=0.0,
                    on_labels=lambda meta, ls: None)
    assert ann.submit(FRAME, {"env": 0}, now=0.0)
    assert binder.entered.wait(timeout=5.0)      # worker parked, queue empty
    for env in range(1, 9):                      # fill maxsize=8 exactly
        assert ann.submit(FRAME, {"env": env}, now=0.0)
    assert ann.submit(FRAME, {"env": 99}, now=0.0) is False  # 9th: full
    assert ann.report()["dropped"] == 1
    assert ann.report()["submitted"] == 9
    binder.release.set()
    ann.stop()
    print("PASS queue overflow drops")


def test_stop_is_clean_and_final() -> None:
    ann = Annotator(ScriptedBinder({}), ["door"], period_s=0.0,
                    on_labels=lambda meta, ls: None)
    assert ann.submit(FRAME, {"env": 0}, now=0.0)
    ann.stop()
    assert not ann._thread.is_alive()
    assert ann.submit(FRAME, {"env": 1}, now=99.0) is False  # post-stop
    ann.stop()                                   # idempotent
    print("PASS stop() joins cleanly and is final")


def test_inert_without_binder() -> None:
    for binder, concepts in ((None, ["door"]), (ScriptedBinder({}), [])):
        ann = Annotator(binder, concepts, period_s=0.0,
                        on_labels=lambda meta, ls: None)
        assert ann.inert
        assert ann.submit(FRAME, {"env": 0}, now=0.0) is False
        ann.stop()                               # safe with no thread
        assert all(v == 0 for v in ann.report().values())
    print("PASS inert without a binder or concepts")


def test_parse_bind_reply() -> None:
    assert parse_bind_reply("YES") is True
    assert parse_bind_reply("  yes, clearly. ") is True
    assert parse_bind_reply("No.") is False
    assert parse_bind_reply("NO") is False
    assert parse_bind_reply("maybe") is None
    assert parse_bind_reply("") is None
    print("PASS bind reply parse")


def test_prompts_json_is_a_concept_list() -> None:
    concepts = load_concepts(PROMPTS_JSON)
    assert isinstance(concepts, list) and len(concepts) == 6
    for concept in concepts:
        assert isinstance(concept, str) and concept.strip()
    print("PASS prompts json loads as nonempty concept strings")


class ScriptedAtBinder:
    """at() answers from a name -> True/False/None table."""

    def __init__(self, script: dict) -> None:
        self.script = script
        self.asked: list[str] = []
        self._lock = threading.Lock()

    def at(self, frame, name):
        assert isinstance(frame, np.ndarray) and frame.dtype == np.uint8
        with self._lock:
            self.asked.append(name)
        return self.script.get(name, False)


def test_arrival_judge_delivers_both_verdicts_meta_intact() -> None:
    """Every answerable claim gets a verdict; the claim snapshot rides
    through untouched so grounding uses claim-time state."""

    binder = ScriptedAtBinder({"castle door": True, "king bob-omb": False})
    verdicts: list = []
    judge = ArrivalJudge(binder, lambda m, v: verdicts.append((m, v)))
    assert not judge.inert
    assert judge.submit(FRAME, {"env": 0, "name": "castle door",
                                "leg_seq": 7})
    assert judge.submit(FRAME, {"env": 1, "name": "king bob-omb"})
    assert _wait(lambda: len(verdicts) == 2)
    judge.stop()
    by_name = {m["name"]: (m, v) for m, v in verdicts}
    meta, verdict = by_name["castle door"]
    assert verdict is True and meta["leg_seq"] == 7
    assert by_name["king bob-omb"][1] is False
    report = judge.report()
    assert report["yes"] == 1 and report["no"] == 1
    assert report["errors"] == 0
    print("PASS arrival judge delivers verdicts with intact meta")


def test_arrival_judge_unanswerable_claims_never_ground() -> None:
    """None (error/garbled) means no verdict at all: unverifiable
    language must not become a place."""

    binder = ScriptedAtBinder({"ghost": None})
    verdicts: list = []
    judge = ArrivalJudge(binder, lambda m, v: verdicts.append((m, v)))
    assert judge.submit(FRAME, {"env": 0, "name": "ghost"})
    assert _wait(lambda: judge.report()["errors"] == 1)
    judge.stop()
    assert verdicts == []
    print("PASS unanswerable claims are counted, never delivered")


def test_arrival_judge_inert_without_binder() -> None:
    judge = ArrivalJudge(None, lambda m, v: None)
    assert judge.inert
    assert judge.submit(FRAME, {"env": 0, "name": "x"}) is False
    judge.stop()
    print("PASS judge is inert without a binder")


if __name__ == "__main__":
    test_rate_limit_per_env_on_injected_clock()
    test_only_yes_labels_delivered_and_none_is_error()
    test_binder_exception_is_counted_not_raised()
    test_on_labels_exception_is_counted_not_raised()
    test_round_robin_covers_all_concepts()
    test_queue_overflow_drops()
    test_stop_is_clean_and_final()
    test_inert_without_binder()
    test_parse_bind_reply()
    test_prompts_json_is_a_concept_list()
    test_arrival_judge_delivers_both_verdicts_meta_intact()
    test_arrival_judge_unanswerable_claims_never_ground()
    test_arrival_judge_inert_without_binder()
    print("ALL PASS mind vlm_role")
