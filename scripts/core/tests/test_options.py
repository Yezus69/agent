"""Golden tests — options.py schemas + §18.1 durable journal.

Run: .venv/Scripts/python.exe scripts/core/tests/test_options.py
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from buckets import Atom, Predicate, bucket_of  # noqa: E402
from options import (  # noqa: E402
    DurableJournal, FailureCode, JournalIntegrityError, JournalWriteError,
    Option, OptionExecution, OptionValidationError, read_journal,
)


def _option(**kw) -> Option:
    args = dict(
        option_id="servo_approach", version="2.1", kind="SERVO",
        initiation=Predicate(atoms=[
            Atom(name="target_visible", comparator="is_true")]),
        policy="servo2.det_heading",
        termination=Predicate(atoms=[
            Atom(name="target_reached", comparator="is_true")]),
        timeout_ticks=600, escalation_k=3, provenance="scripted",
        failure_taxonomy=[
            FailureCode(code="never_visible",
                        telemetry_features=["scan_coverage", "dvis_max"]),
            FailureCode(code="lost_track",
                        telemetry_features=["last_dvis", "ticks_held"],
                        disambiguator="redetect_probe"),
        ])
    args.update(kw)
    return Option(**args)


def _execution(**kw) -> OptionExecution:
    key = bucket_of("servo_approach", "2.1", "WORLD", None, None,
                    None, {})
    args = dict(ts=1000.5, boot_id="b1", slot=0,
                option_id="servo_approach", option_version="2.1",
                ring="claim", context={"screen": "WORLD"},
                bucket_key=key, started_tick=100, ended_tick=400,
                outcome="success")
    args.update(kw)
    return OptionExecution(**args)


def test_option_validation() -> None:
    _option()                                        # fixture is valid
    term = Predicate(atoms=[Atom(name="x", comparator="is_true")])
    for bad in (
        dict(kind="WALK"),
        dict(option_id="bad|id"),
        dict(version="one"),
        dict(initiation={"atoms": []}),              # dict, not Predicate
        dict(policy=""),
        dict(termination=None),                      # non-EXPLORE needs it
        dict(termination=Predicate()),               # empty conjunction
        dict(kind="EXPLORE", termination=term),      # EXPLORE: no bit (§5)
        dict(timeout_ticks=0),
        dict(timeout_ticks=True),
        dict(deadline_s=-2.0),
        dict(escalation_k=0),
        dict(provenance="hand-tuned"),
        dict(failure_taxonomy=[FailureCode(code="a"),
                               FailureCode(code="a")]),   # dup codes
        dict(failure_taxonomy=[{"code": "a"}]),      # dict, not FailureCode
        dict(gates=[42]),
    ):
        try:
            _option(**bad)
        except OptionValidationError:
            continue
        raise AssertionError(f"accepted bad option {bad}")
    # EXPLORE with termination None is legal
    assert _option(kind="EXPLORE", termination=None).termination is None
    for bad_fc in (dict(code="a b"), dict(code="ok",
                                          telemetry_features=[""])):
        try:
            FailureCode(**bad_fc)
            raise AssertionError(f"accepted bad code {bad_fc}")
        except OptionValidationError:
            pass


def test_option_roundtrip() -> None:
    o = _option(deadline_s=20.0, gates=["runs/x/servo-gates.json"])
    o2 = Option.from_row(json.loads(json.dumps(o.to_row())))
    assert o2 == o
    assert isinstance(o2.initiation, Predicate)
    assert isinstance(o2.failure_taxonomy[1], FailureCode)
    e = _option(kind="EXPLORE", termination=None, option_id="wander",
                failure_taxonomy=[])
    assert Option.from_row(json.loads(json.dumps(e.to_row()))) == e


def test_execution_validation() -> None:
    _execution()                                     # fixture is valid
    _execution(outcome="fail", code="timeout_far")
    _execution(outcome="censored", censor_reason="boot_end")
    key_c1 = bucket_of("servo_approach", "2.1", "WORLD", 1, "n00007",
                       None, {})
    _execution(bucket_key=key_c1,
               context={"screen": "WORLD", "course": 1, "node": "n00007"})
    for bad in (
        dict(outcome="fail"),                        # fail needs code
        dict(outcome="success", code="x"),           # code is fail-only
        dict(outcome="censored"),                    # needs censor_reason
        dict(outcome="success", censor_reason="x"),
        dict(outcome="won"),
        dict(ring="ring2"),
        dict(context={"screen": "WORLD", "extra": 1}),
        dict(context={}),                            # needs screen
        dict(started_tick=500),                      # ended < started
        dict(ts=-1.0),
        dict(ts=math.nan),
        dict(ts=math.inf),
        dict(boot_id="bad boot"),
        dict(slot=-1),
        dict(slot=True),
        dict(pre_gate=1),
        dict(target_id="bad target"),
        dict(target_class="bad class"),
        dict(execution_ref="bad ref"),
        dict(provenance=[]),
        dict(provenance={"score": math.inf}),
        dict(telemetry=[]),
        dict(telemetry={"bad feature": 1}),
        dict(telemetry={"x": math.nan}),
        dict(schema_version=0),
        dict(schema_version=True),
        dict(bucket_key="not-a-key"),
        # bucket_key cross-checks: the key mint must agree with the row
        dict(bucket_key=bucket_of("menu_escape", "2.1", "WORLD",
                                  None, None, None, {})),
        dict(bucket_key=bucket_of("servo_approach", "3.0", "WORLD",
                                  None, None, None, {})),
        dict(bucket_key=bucket_of("servo_approach", "2.1", "TITLE",
                                  None, None, None, {})),
        dict(bucket_key=key_c1),                     # course/node not in ctx
    ):
        try:
            _execution(**bad)
        except OptionValidationError:
            continue
        raise AssertionError(f"accepted bad execution {bad}")


def test_execution_roundtrip() -> None:
    rows = [
        _execution(),
        _execution(outcome="fail", code="lost_track", pre_gate=True),
        _execution(outcome="censored", censor_reason="stop_file",
                   ring="practice", target_id="ent-004",
                   target_class="cls-01", execution_ref="s25.b1.x0002",
                   provenance={"source": "live", "revision": 1},
                   telemetry={"reads": 3, "margin": 0.25,
                              "flags": [True, None]}),
    ]
    for e in rows:
        e2 = OptionExecution.from_row(json.loads(json.dumps(e.to_row())))
        assert e2 == e


def test_journal_basics() -> None:
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "ledgers" / "options.journal.jsonl"
        with DurableJournal(path, fsync=False) as j:
            assert j.next_seq == 0
            assert j.append({"slot": 0}) == 0
            assert j.append({"slot": 1}) == 1
        rows, rep = read_journal(path)
        assert rows == [{"slot": 0}, {"slot": 1}]
        assert rep.n_rows == 2 and not rep.truncated_tail
        # reopen continues the sequence
        with DurableJournal(path, fsync=False) as j2:
            assert j2.next_seq == 2
            j2.append({"slot": 2})
        rows, rep = read_journal(path)
        assert [r["slot"] for r in rows] == [0, 1, 2]
        assert not rep.truncated_tail


def test_journal_torn_tail_recovery() -> None:
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "j.jsonl"
        with DurableJournal(path, fsync=False) as j:
            for i in range(3):
                j.append({"slot": i})
        raw = path.read_bytes()
        path.write_bytes(raw[:-7])          # crash mid-append: torn tail
        rows, rep = read_journal(path)
        assert [r["slot"] for r in rows] == [0, 1] and rep.truncated_tail
        # reopen repairs the tail and continues from the good sequence
        with DurableJournal(path, fsync=False) as j2:
            assert j2.next_seq == 2
            j2.append({"slot": 9})
        rows, rep = read_journal(path)
        assert [r["slot"] for r in rows] == [0, 1, 9]
        assert not rep.truncated_tail


def test_journal_corrupt_interior_fails_loudly() -> None:
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "j.jsonl"
        with DurableJournal(path, fsync=False) as j:
            for i in range(3):
                j.append({"slot": i})
        raw = path.read_bytes()
        assert raw.count(b'"slot": 1') == 1
        path.write_bytes(raw.replace(b'"slot": 1', b'"slot": 7'))
        for op in (lambda: read_journal(path),
                   lambda: DurableJournal(path, fsync=False)):
            try:
                op()
                raise AssertionError("accepted corrupt interior record")
            except JournalIntegrityError:
                pass


def test_journal_single_writer_and_fail_loudly() -> None:
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "j.jsonl"
        j = DurableJournal(path, fsync=False)
        try:
            DurableJournal(path, fsync=False)
            raise AssertionError("second in-process writer accepted")
        except JournalWriteError:
            pass
        j.close()
        j2 = DurableJournal(path, fsync=False)      # legal after close
        j2.append({"ok": 1})
        j2.close()
        try:
            j2.append({"ok": 2})
            raise AssertionError("append after close accepted")
        except JournalWriteError:
            pass

        class FailingFH:                    # everything fails to persist
            def tell(self):
                return 0

            def write(self, b):
                raise OSError("disk gone")

            def seek(self, *a):
                pass

            def truncate(self, *a):
                pass

            def flush(self):
                pass

            def close(self):
                pass

        j3 = DurableJournal(Path(td) / "j2.jsonl", retries=2,
                            backoff_s=0.0, fsync=False)
        j3._fh = FailingFH()
        try:
            j3.append({"x": 1})             # NEVER silently dropped
            raise AssertionError("lossy append did not raise")
        except JournalWriteError:
            pass
        j3.close()


def test_journal_partial_append_rollback_is_durable_and_retryable() -> None:
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "rollback.jsonl"
        journal = DurableJournal(
            path, retries=1, backoff_s=0.0, fsync=False)
        inner = journal._fh

        class PartialThenHealthy:
            def __init__(self):
                self.partial = True
                self.truncate_fault = True

            def tell(self):
                return inner.tell()

            def write(self, body):
                if self.partial:
                    self.partial = False
                    return inner.write(body[:7])
                return inner.write(body)

            def seek(self, *args):
                return inner.seek(*args)

            def truncate(self, *args):
                if self.truncate_fault:
                    self.truncate_fault = False
                    raise OSError("injected first rollback failure")
                return inner.truncate(*args)

            def flush(self):
                return inner.flush()

            def fileno(self):
                return inner.fileno()

            def close(self):
                return inner.close()

        journal._fh = PartialThenHealthy()
        assert journal.append({"slot": 7}) == 0
        journal.close()
        rows, report = read_journal(path)
        assert rows == [{"slot": 7}]
        assert not report.truncated_tail


def test_journal_failed_rollback_poison_is_fail_closed() -> None:
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "poison.jsonl"
        journal = DurableJournal(
            path, retries=1, backoff_s=0.0, fsync=False)
        inner = journal._fh

        class Unrollbackable:
            def tell(self):
                return inner.tell()

            def write(self, body):
                inner.write(body[:5])
                inner.flush()
                raise OSError("injected partial append")

            def seek(self, *args):
                return inner.seek(*args)

            def truncate(self, *args):
                raise OSError("persistent rollback failure")

            def flush(self):
                return inner.flush()

            def fileno(self):
                return inner.fileno()

            def close(self):
                return inner.close()

        journal._fh = Unrollbackable()
        try:
            journal.append({"slot": 1})
        except JournalWriteError as error:
            assert "journal is poisoned" in str(error)
        else:
            raise AssertionError("failed rollback did not poison journal")
        try:
            journal.append({"slot": 2})
        except JournalWriteError as error:
            assert "journal is poisoned" in str(error)
        else:
            raise AssertionError("poisoned journal accepted another row")
        try:
            journal.close()
        except OSError:
            # The deliberately corrupt proxy can surface again at close;
            # append already failed closed and never advanced its sequence.
            pass


def test_journal_options_integration() -> None:
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "options.journal.jsonl"
        execs = [
            _execution(ts=1.0),
            _execution(ts=2.0, outcome="fail", code="never_visible"),
            _execution(ts=3.0, outcome="censored",
                       censor_reason="boot_end", ring="practice"),
        ]
        with DurableJournal(path, fsync=False) as j:
            for e in execs:
                j.append(e.to_row())
        rows, rep = read_journal(path)
        assert rep.n_rows == 3 and not rep.truncated_tail
        back = [OptionExecution.from_row(r) for r in rows]
        assert back == execs


def test_write_gate_report_versioned() -> None:
    """I12 golden (audit round 2 item 4): gate writes never
    overwrite — versioned file + latest-pointer; an existing
    revision refuses. The nearest wrong neighbour is the old
    open(GATES_PATH, 'w') overwrite."""
    import json as _json

    from options import JournalWriteError, write_gate_report
    with tempfile.TemporaryDirectory() as td:
        base = Path(td) / "x-gates.json"
        p1 = write_gate_report(base, {"all_pass": True, "n": 1})
        assert p1.name == "x-gates-r1.json"
        ptr = _json.load(open(base))
        assert ptr["latest"] == "x-gates-r1.json"
        assert ptr["revision"] == 1
        # S18: the pointer sha256 is over the versioned file's
        # ACTUAL BYTES (wrong neighbour: text-mode CRLF translation
        # silently breaking the hash on Windows)
        import hashlib as _hl
        assert _hl.sha256(p1.read_bytes()).hexdigest() \
            == ptr["sha256"]
        r1 = _json.load(open(p1))
        assert r1["all_pass"] is True and r1["revision"] == 1
        # second run: next free revision; r1 bytes untouched
        p2 = write_gate_report(base, {"all_pass": False, "n": 2})
        assert p2.name == "x-gates-r2.json"
        assert _json.load(open(p1))["all_pass"] is True
        assert _json.load(open(base))["latest"] == "x-gates-r2.json"
        # explicit revision collision refuses (immutability)
        try:
            write_gate_report(base, {"revision": 2, "n": 3})
            raise AssertionError("overwrote an existing revision")
        except JournalWriteError:
            pass
        # explicit fresh revision honoured
        p5 = write_gate_report(base, {"revision": 5, "n": 4})
        assert p5.name == "x-gates-r5.json"
        assert _json.load(open(base))["revision"] == 5
        # S18: a revisionless write after r5 continues AFTER the
        # pointer's revision (wrong neighbour: restarting at r1 and
        # semantically colliding with an archived r1)
        p6 = write_gate_report(base, {"n": 5})
        assert p6.name == "x-gates-r6.json"
        assert _json.load(open(base))["revision"] == 6


def test_refuse_existing() -> None:
    """S18 item 4 golden: learned-artifact writes are immutable —
    the guard raises on an existing path and passes a fresh one.
    Wrong neighbour: the old bare np.savez/open('w') overwrite."""
    from options import JournalWriteError, refuse_existing
    with tempfile.TemporaryDirectory() as td:
        fresh = Path(td) / "bank-v1.npz"
        assert refuse_existing(fresh) == fresh    # fresh path passes
        fresh.write_bytes(b"x")
        try:
            refuse_existing(fresh)
            raise AssertionError("guard passed an existing artifact")
        except JournalWriteError:
            pass


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok {name}")
    print("all options tests pass")
