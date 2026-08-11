"""Golden tests — registries.py PredicateRegistry + EntityRegistry.

Run: .venv/Scripts/python.exe scripts/core/tests/test_registries.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from registries import (  # noqa: E402
    EntityClassEntry, EntityRegistry, PredicateEntry, PredicateRegistry,
    RegistryViolationError, check_provenance,
)

ELIC = {"source": "elicitation", "session_id": "s-001",
        "template_hash": "th-abc123", "frame_refs": ["b1/t000100.jpg"]}
EXPT = {"source": "experiment", "experiment_id": "exp-007"}
WAIV = {"source": "builder", "waiver_ref": "manifest-waiver-2026-08-08-1"}


def _pred(pid="p0001", name="door open", sig=None, scope="BOOT", **kw):
    return PredicateEntry(
        predicate_id=pid, name=name,
        arg_signature=["str"] if sig is None else sig, scope=scope,
        provenance=dict(ELIC), **kw)


def _ent(cid="c0001", alias="tall stone structure", **kw):
    return EntityClassEntry(
        class_id=cid, provenance=dict(ELIC),
        elicited_aliases=[{"name": alias, "source": "s-001",
                           "status": "accepted"}], **kw)


def test_provenance_and_entry_validation() -> None:
    for prov in (ELIC, EXPT, WAIV):
        check_provenance(dict(prov))
    for bad in (
        None, {}, {"source": "vibes"},
        {"source": "elicitation", "session_id": "s"},      # no hash/frames
        {"source": "elicitation", "session_id": "s",
         "template_hash": "h", "frame_refs": "f.jpg"},     # not a list
        {"source": "builder"},                              # no waiver (I-F)
        {"source": "experiment"},
    ):
        try:
            check_provenance(bad)
            raise AssertionError(f"accepted provenance {bad!r}")
        except RegistryViolationError:
            pass
    for bad in (
        dict(pid="bad id"), dict(name=""), dict(sig=["float"]),
        dict(scope="GLOBAL"), dict(persistence_class="ETERNAL"),
        dict(mutex_group="a b"), dict(status="zombie"),
        dict(alias_candidates=[{"id": "p9", "evidence": "hunch",
                                "status": "candidate"}]),
    ):
        try:
            _pred(**bad)
            raise AssertionError(f"accepted bad entry {bad}")
        except RegistryViolationError:
            pass
    for bad in (
        dict(alias="x", perception_link={}),
        dict(alias="x", perception_link={"pointer_prototype_id": "p",
                                         "detector_class": "d"}),
        dict(alias="x", perception_link={"detector_class": ""}),
        dict(alias="x", family_links=[{"family_id": "f", "status": "eh",
                                       "version": 1}]),
    ):
        try:
            _ent(**bad)
            raise AssertionError(f"accepted bad entity {bad}")
        except RegistryViolationError:
            pass
    # entry rows are lossless through real json
    p = _pred(mutex_group="door_state", persistence_class="IRREVERSIBLE")
    assert PredicateEntry.from_row(json.loads(json.dumps(p.to_row()))) == p
    e = _ent(perception_link={"detector_class": "cls-01"})
    assert EntityClassEntry.from_row(
        json.loads(json.dumps(e.to_row()))) == e


def test_canonicalization_gate() -> None:
    reg = PredicateRegistry()
    reg.register(_pred("p0001", "door open", sig=["str"]))
    a = reg.canonical_atom("door open", "is_true", args=["n00007"])
    assert a.name == "p0001" and a.args == ["n00007"]
    assert reg.canonical_atom("p0001", "is_true", args=["n7"]).name == \
        "p0001"
    # THE §4.5 LAW: unregistered strings are schema violations
    for name in ("gate ajar", "p9999"):
        try:
            reg.canonical_atom(name, "is_true", args=["n7"])
            raise AssertionError(f"accepted unregistered {name!r}")
        except RegistryViolationError:
            pass
    # signature enforcement: arity + slot types
    for args in ([], ["a", "b"], [7]):
        try:
            reg.canonical_atom("door open", "is_true", args=args)
            raise AssertionError(f"accepted args {args}")
        except RegistryViolationError:
            pass
    # duplicate id / duplicate name rejected
    for dup in (_pred("p0001", "other name"),
                _pred("p0002", "door open")):
        try:
            reg.register(dup)
            raise AssertionError("accepted duplicate")
        except RegistryViolationError:
            pass


def test_negation_and_mutex() -> None:
    reg = PredicateRegistry()
    reg.register(_pred("p0010", "door open", sig=[],
                       mutex_group="door_state"))
    reg.register(_pred("p0011", "door closed", sig=[],
                       mutex_group="door_state",
                       negation_of="p0010"))
    assert reg.entry("p0010").negation_of == "p0011"    # backlink (§4.5)
    # mutex members must share signature and scope — one belief field
    for bad in (dict(sig=["int"]), dict(scope="SAVE_FILE", sig=[])):
        try:
            reg.register(_pred("p0012", "door jammed",
                               mutex_group="door_state", **bad))
            raise AssertionError(f"accepted mutex mismatch {bad}")
        except RegistryViolationError:
            pass
    # conflicting negation rejected
    try:
        reg.register(_pred("p0013", "door sealed", sig=[],
                           negation_of="p0010"))
        raise AssertionError("accepted second negation of p0010")
    except RegistryViolationError:
        pass
    assert reg.mutex_members("door_state") == ["p0010", "p0011"]
    assert reg.absorbing_members("door_state") == []
    # persistence: experiment-gated, monotonic upgrades only (§17.9)
    reg.upgrade_persistence("p0011", "IRREVERSIBLE", "exp-009")
    assert reg.absorbing_members("door_state") == ["p0011"]
    for bad in (dict(name_or_id="p0011", new_class="BOOT_LOCAL",
                     experiment_id="exp-010"),        # downgrade
                dict(name_or_id="p0010", new_class="SAVE_PERSISTENT",
                     experiment_id="")):              # no experiment
        try:
            reg.upgrade_persistence(**bad)
            raise AssertionError(f"accepted {bad}")
        except RegistryViolationError:
            pass
    h = reg.entry("p0011").history[-1]
    assert h["op"] == "persistence" and h["experiment_id"] == "exp-009"


def test_alias_merge_split_cycle() -> None:
    reg = PredicateRegistry()
    reg.register(_pred("p0020", "entrance unlocked", sig=[]))
    reg.register(_pred("p0021", "gate open", sig=[]))
    # merge without recorded evidence is illegal (§4.5)
    try:
        reg.merge("p0020", "p0021")
        raise AssertionError("merged without alias evidence")
    except RegistryViolationError:
        pass
    reg.propose_alias("entrance unlocked", "gate open",
                      "behavioral-coflip")
    reg.merge("p0020", "p0021")
    # the absorbed name and id now resolve to the canonical id
    assert reg.resolve("gate open") == "p0020"
    assert reg.resolve("p0021") == "p0020"
    assert reg.canonical_atom("gate open", "is_true").name == "p0020"
    assert reg.entry("p0021").predicate_id == "p0020"
    cand = reg._entries["p0020"].alias_candidates[0]
    assert cand["status"] == "accepted"
    # REVERSIBLE (§4.5): split restores the absorbed entry
    reg.split("p0021")
    assert reg.resolve("p0021") == "p0021"
    assert reg.resolve("gate open") == "p0021"
    assert cand["status"] == "rejected"
    assert reg._entries["p0021"].history[-1]["op"] == "split"
    try:
        reg.split("p0021")                  # not merged any more
        raise AssertionError("split a live entry")
    except RegistryViolationError:
        pass
    # merges never touch mutex members in v1 (D10)
    reg.register(_pred("p0022", "held", sig=[], mutex_group="grip"))
    reg.register(_pred("p0023", "grabbed", sig=[]))
    reg.propose_alias("p0022", "p0023", "vlm-compare")
    try:
        reg.merge("p0022", "p0023")
        raise AssertionError("merged a mutex member")
    except RegistryViolationError:
        pass


def test_predicate_journal_replay() -> None:
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "predicates.journal.jsonl"
        reg = PredicateRegistry.open(path, fsync=False)
        reg.register(_pred("p0001", "door open", sig=["str"]))
        reg.register(_pred("p0002", "door passable", sig=["str"]))
        reg.propose_alias("p0001", "p0002", "vlm-compare")
        reg.merge("p0001", "p0002")
        reg.upgrade_persistence("p0001", "SAVE_PERSISTENT", "exp-001")
        snapshot = reg.to_rows()
        reg.close()
        reg2 = PredicateRegistry.open(path, fsync=False)
        assert reg2.to_rows() == snapshot           # replay == state
        assert reg2.resolve("door passable") == "p0001"
        reg2.split("p0002")                         # journal continues
        reg2.close()
        reg3 = PredicateRegistry.open(path, fsync=False)
        assert reg3.resolve("p0002") == "p0002"
        reg3.close()


def test_entity_registry() -> None:
    reg = EntityRegistry()
    reg.register_class(_ent("c0001", "tall stone structure"))
    assert reg.resolve("c0001") == "c0001"
    assert reg.resolve("tall stone structure") == "c0001"
    try:
        reg.resolve("small moving creature")        # §4.5 law, entities
        raise AssertionError("accepted unregistered class")
    except RegistryViolationError:
        pass
    # candidate aliases do not resolve until accepted
    reg.add_alias("c0001", "grey tower", "s-002")
    try:
        reg.resolve("grey tower")
        raise AssertionError("candidate alias resolved")
    except RegistryViolationError:
        pass
    reg.set_alias_status("c0001", "grey tower", "accepted")
    assert reg.resolve("grey tower") == "c0001"
    # accepted names are exclusive across classes
    reg.register_class(_ent("c0002", "wooden signpost"))
    try:
        reg.add_alias("c0002", "grey tower", "s-003", status="accepted")
        raise AssertionError("accepted colliding alias")
    except RegistryViolationError:
        pass
    # family links + perception link lifecycle
    reg.link_family("c0001", "fam-structures", "hypothesis")
    reg.link_family("c0001", "fam-structures", "merged")
    fl = reg.entry("c0001").family_links
    assert len(fl) == 1 and fl[0]["status"] == "merged"
    assert reg.entry("c0001").perception_link is None   # absent, honest
    reg.set_perception_link("c0001", {"detector_class": "det-castle-v3"})
    assert reg.entry("c0001").perception_link == {
        "detector_class": "det-castle-v3"}
    try:
        reg.set_perception_link("c0001", {"detector_class": "d",
                                          "pointer_prototype_id": "p"})
        raise AssertionError("accepted two-key perception link")
    except RegistryViolationError:
        pass


def test_predicate_producer() -> None:
    """S18 item 3 golden: producer links (the perception_link
    precedent applied to predicates). Wrong neighbours pinned: a
    producer-less predicate stays None (absent, not guessed); a
    malformed producer refuses; re-pointing to a DIFFERENT producer
    refuses; identical re-link is idempotent; the event survives
    journal replay."""
    from registries import check_producer

    reg = PredicateRegistry()
    reg.register(_pred("star-latched"))
    assert reg.entry("star-latched").producer is None
    good = {"kind": "event_latch", "event": "STAR",
            "instrument": "eye-v1 E3v3", "gate_ref":
            "runs/phase2/eye-gates.json"}
    reg.set_producer("star-latched", good)
    e = reg.entry("star-latched")
    assert e.producer == good and e.version == 2
    reg.set_producer("star-latched", dict(good))     # idempotent
    assert reg.entry("star-latched").version == 2
    try:
        reg.set_producer("star-latched",
                         dict(good, event="TRANSITION"))
        raise AssertionError("re-pointed an existing producer")
    except RegistryViolationError:
        pass
    for bad in ({"kind": "event_latch"},
                dict(good, event="ENTRY"),
                dict(good, instrument=""),
                dict(good, kind="field"), "E3v3", None):
        try:
            check_producer(bad)
            raise AssertionError(f"accepted bad producer {bad!r}")
        except RegistryViolationError:
            pass
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "preds.journal.jsonl"
        reg = PredicateRegistry.open(path, fsync=False)
        reg.register(_pred("star-latched"))
        reg.set_producer("star-latched", good)
        reg.close()
        reg2 = PredicateRegistry.open(path, fsync=False)
        assert reg2.entry("star-latched").producer == good
        reg2.close()


def test_readonly_replay() -> None:
    """S18 golden (audit r1 finding 1): .replay() rebuilds state
    WITHOUT opening the journal for append — it works on a
    read-only file. Wrong neighbour: .open(), which attaches a
    writer and fails under a read-only tree."""
    import os
    import stat

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "preds.journal.jsonl"
        reg = PredicateRegistry.open(path, fsync=False)
        reg.register(_pred("door-open"))
        reg.close()
        os.chmod(path, stat.S_IREAD)
        try:
            reg2 = PredicateRegistry.replay(path)
            assert reg2.entry("door-open").predicate_id \
                == "door-open"
            assert reg2._journal is None
        finally:
            os.chmod(path, stat.S_IREAD | stat.S_IWRITE)
        epath = Path(td) / "ents.journal.jsonl"
        ereg = EntityRegistry.open(epath, fsync=False)
        ereg.register_class(_ent("c0001", "tall stone structure"))
        ereg.close()
        os.chmod(epath, stat.S_IREAD)
        try:
            ereg2 = EntityRegistry.replay(epath)
            assert ereg2.entry("c0001").class_id == "c0001"
        finally:
            os.chmod(epath, stat.S_IREAD | stat.S_IWRITE)
    print("ok test_readonly_replay")


def test_entity_journal_replay() -> None:
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "entities.journal.jsonl"
        reg = EntityRegistry.open(path, fsync=False)
        reg.register_class(_ent("c0001", "tall stone structure"))
        reg.add_alias("c0001", "grey tower", "s-002")
        reg.set_alias_status("c0001", "grey tower", "accepted")
        reg.link_family("c0001", "fam-structures", "hypothesis")
        reg.set_perception_link("c0001", {"pointer_prototype_id":
                                          "proto-0001"})
        snapshot = reg.to_rows()
        reg.close()
        reg2 = EntityRegistry.open(path, fsync=False)
        assert reg2.to_rows() == snapshot
        assert reg2.resolve("grey tower") == "c0001"
        reg2.close()


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok {name}")
    print("all registries tests pass")
