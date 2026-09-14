from types import SimpleNamespace

import numpy as np
import pytest

from couch.memory.replay import LEDGER_KIND, TABLES
from couch.runtime.teacher_loop import TeacherLoop

CRITERION = "The character stands beyond the open doorway."


def context():
    tables = {name: np.zeros(1, dtype=TABLES[name]) for name in ("ledger", "attempts", "verify_labels")}
    event, attempt, label = (tables[name][0] for name in ("ledger", "attempts", "verify_labels"))
    event["instance"], event["schema_id"], event["t"] = 7, 2, 1400
    event["kind"], event["confirmation"] = LEDGER_KIND.index("completion"), 1
    attempt["instance"], attempt["schema_id"], attempt["t_start"], attempt["t_end"] = 7, 2, 1000, 1400
    attempt["evidence"] = CRITERION.encode()
    label["instance"], label["before_t"], label["after_t"], label["query_t"], label["answer"] = 7, 1000, 1200, 1399, 1
    loop = TeacherLoop.__new__(TeacherLoop)
    loop.source, loop.hz = SimpleNamespace(rows=lambda name: tables[name]), 10
    loop.schemas = SimpleNamespace(text={})
    done = dict(text="Pass through the visible doorway", instance=7, schema_id=2, t=1400, node=3, soft=False)
    return loop, tables, done


def test_exact_independent_completion_carries_quoted_historical_predicate():
    loop, tables, done = context()
    line = loop.done_str([done])[0]
    assert "completion recorded at t=140 s" in line
    assert "independent VERIFY confirmed this historical criterion" in line
    assert "frames t=100 and t=120 s" in line and CRITERION in line
    assert "currently" not in line and "still" not in line
    assert loop.done_str([]) == []
    assert loop.done_str([{**done, "undone": True}])[0].endswith("; undone")


@pytest.mark.parametrize(
    "fault",
    [
        "soft",
        "code_confirmed",
        "unconfirmed",
        "wrong_event",
        "wrong_attempt",
        "unfinished",
        "wrong_label",
        "wrong_before",
        "future_after",
        "late_reply",
        "no_answer",
        "unknown",
        "empty_evidence",
    ],
)
def test_soft_unconfirmed_or_mismatched_records_never_claim_independent_predicate(fault):
    loop, tables, done = context()
    event, attempt, label = (tables[name][0] for name in ("ledger", "attempts", "verify_labels"))
    if fault == "soft":
        done["soft"], event["soft"] = True, 1
    elif fault == "code_confirmed":
        event["confirmation"] = 0
    elif fault == "unconfirmed":
        event["confirmation"] = -1
    elif fault == "wrong_event":
        event["instance"] = 8
    elif fault == "wrong_attempt":
        attempt["instance"] = 8
    elif fault == "unfinished":
        attempt["t_end"] = -1
    elif fault == "wrong_label":
        label["instance"] = 8
    elif fault == "wrong_before":
        label["before_t"] = 999
    elif fault == "future_after":
        label["after_t"] = 1500
    elif fault == "late_reply":
        label["query_t"] = 1500
    elif fault == "no_answer":
        label["answer"] = 0
    elif fault == "unknown":
        label["answer"] = 2
    else:
        attempt["evidence"] = b""
    line = loop.done_str([done])[0]
    assert "independent VERIFY" not in line and CRITERION not in line
    assert ("tentative completion" in line) == (fault == "soft")
