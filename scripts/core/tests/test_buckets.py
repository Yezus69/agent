"""Golden tests — buckets.py predicate grammar v1 + versioned bucket_of.

Run: .venv/Scripts/python.exe scripts/core/tests/test_buckets.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from buckets import (  # noqa: E402
    BUCKET_OF_VERSION, FALSE, TRUE, UNKNOWN, Atom, BucketKeyError,
    FieldView, Predicate, PredicateValidationError, bucket_of,
    evaluate_atom, evaluate_predicate, field_key, parse_bucket_key,
    version_major,
)

V = "VERIFIED"
H = "HYPOTHESIS"
S = "STALE"


def _fields(**named):
    """name -> (value, tier) for arg-less fields."""

    return {field_key(k): FieldView(value=v, tier=t)
            for k, (v, t) in named.items()}


def test_atom_validation() -> None:
    for bad in (
        dict(name="x", comparator="!=", literal=1),        # bad comparator
        dict(name="x", comparator="is_true", literal=1),   # literal illegal
        dict(name="x", comparator="is_verified_true", literal=False),
        dict(name="x", comparator=">=", literal="5"),      # str for numeric
        dict(name="x", comparator=">=", literal=True),     # bool for numeric
        dict(name="x", comparator=">=", literal=None),
        dict(name="x", comparator="<=", literal=float("inf")),
        dict(name="x", comparator="==", literal=None),
        dict(name="x", comparator="==", literal=[1]),      # bad literal type
        dict(name="x", comparator="==", literal="true"),   # bool lexeme
        dict(name="x", comparator="==", literal="5"),      # int lexeme
        dict(name="x", comparator="==", literal="bad|str"),
        dict(name="", comparator="is_true"),               # empty name
        dict(name="a|b", comparator="is_true"),            # unsafe name
        dict(name="x", comparator="is_true", args=[1.5]),  # float arg
        dict(name="x", comparator="is_true", args=[True]),  # bool arg
        dict(name="x", comparator="is_true", args=["a:b"]),  # unsafe arg
        dict(name="x", comparator="is_true", args=["007"]),  # int lexeme
        dict(name="x", comparator="is_true", args="n7"),   # args not a list
    ):
        try:
            Atom(**bad)
        except PredicateValidationError:
            continue
        raise AssertionError(f"accepted bad atom {bad}")
    try:
        Predicate(atoms=[{"name": "x"}])
        raise AssertionError("accepted non-Atom in Predicate")
    except PredicateValidationError:
        pass
    for bad_fv in (dict(value=1, tier="GOLD"), dict(value=[1], tier=V)):
        try:
            FieldView(**bad_fv)
            raise AssertionError(f"accepted bad FieldView {bad_fv}")
        except PredicateValidationError:
            pass


def test_roundtrip() -> None:
    atoms = [
        Atom(name="at_node", comparator="is_true", args=["n00007"]),
        Atom(name="star_count", comparator=">=", literal=1),
        Atom(name="health", comparator="<=", literal=2.5),
        Atom(name="screen", comparator="==", literal="WORLD"),
        Atom(name="paused", comparator="==", literal=False),
        Atom(name="slot_used", comparator="is_verified_true", args=["a", 2]),
    ]
    for a in atoms:
        assert Atom.from_row(a.to_row()) == a
        # through real jsonl encoding, not just dict identity
        assert Atom.from_row(json.loads(json.dumps(a.to_row()))) == a
    p = Predicate(atoms=atoms)
    p2 = Predicate.from_row(json.loads(json.dumps(p.to_row())))
    assert p2 == p
    assert Predicate.from_row(Predicate().to_row()) == Predicate()


def test_atom_evaluation() -> None:
    fields = _fields(
        star_count=(3, V), health=(2.5, V), screen=("WORLD", V),
        alive=(True, V), door_open=(False, V),
        coin_count=(7, H), act=(2, S),
    )
    for atom, want in (
        (Atom(name="star_count", comparator=">=", literal=1), TRUE),
        (Atom(name="star_count", comparator=">=", literal=4), FALSE),
        (Atom(name="star_count", comparator="<=", literal=3), TRUE),
        (Atom(name="health", comparator="<=", literal=2.0), FALSE),
        (Atom(name="star_count", comparator="==", literal=3), TRUE),
        (Atom(name="screen", comparator="==", literal="WORLD"), TRUE),
        (Atom(name="screen", comparator="==", literal="TITLE"), FALSE),
        (Atom(name="alive", comparator="is_true"), TRUE),
        (Atom(name="door_open", comparator="is_true"), FALSE),
        (Atom(name="missing", comparator="is_true"), UNKNOWN),
        (Atom(name="coin_count", comparator=">=", literal=1), UNKNOWN),  # H
        (Atom(name="act", comparator="==", literal=2), UNKNOWN),         # S
    ):
        got = evaluate_atom(atom, fields)
        assert got == want, f"{atom} -> {got}, want {want}"
    # v1 strict mode: is_verified_true coincides with is_true everywhere
    for name in ("alive", "door_open", "missing"):
        a = Atom(name=name, comparator="is_true")
        b = Atom(name=name, comparator="is_verified_true")
        assert evaluate_atom(a, fields) == evaluate_atom(b, fields)
    # type mismatches raise loudly — never UNKNOWN, never a bool coercion
    for atom in (
        Atom(name="star_count", comparator="is_true"),       # int not bool
        Atom(name="screen", comparator=">=", literal=1),     # str not num
        Atom(name="alive", comparator=">=", literal=1),      # bool not num
        Atom(name="screen", comparator="==", literal=3),     # str vs int
        Atom(name="alive", comparator="==", literal=1),      # bool vs int
        Atom(name="star_count", comparator="==", literal=True),
    ):
        try:
            evaluate_atom(atom, fields)
            raise AssertionError(f"no raise for {atom}")
        except PredicateValidationError:
            pass


def test_unknown_propagation() -> None:
    fields = _fields(alive=(True, V), door_open=(False, V),
                     coin_count=(7, H))
    t = Atom(name="alive", comparator="is_true")
    f = Atom(name="door_open", comparator="is_true")
    u = Atom(name="coin_count", comparator=">=", literal=1)
    assert evaluate_predicate(Predicate(atoms=[t, t]), fields) == TRUE
    assert evaluate_predicate(Predicate(atoms=[t, f]), fields) == FALSE
    assert evaluate_predicate(Predicate(atoms=[t, u]), fields) == UNKNOWN
    # the §17.5 letter, pinned: UNKNOWN dominates FALSE (non-Kleene) —
    # "a predicate with any UNKNOWN atom is UNKNOWN (not false)"
    assert evaluate_predicate(Predicate(atoms=[f, u]), fields) == UNKNOWN
    # empty conjunction is vacuously TRUE
    assert evaluate_predicate(Predicate(), fields) == TRUE


def test_version_major() -> None:
    for v, want in (("1.2", 1), ("v2.0", 2), ("V3", 3), (4, 4), ("10", 10)):
        assert version_major(v) == want, v
    for bad in ("", "x", "v", ".", "-1", -1, True, None, 1.5):
        try:
            version_major(bad)
            raise AssertionError(f"accepted option_version {bad!r}")
        except BucketKeyError:
            pass


def test_bucket_key_golden() -> None:
    fields = {
        field_key("at_node", ["n00007"]): FieldView(value=True, tier=V),
        field_key("door_open", ["n00007"]): FieldView(value=False, tier=V),
        field_key("star_count"): FieldView(value=3, tier=V),
        field_key("coin_count"): FieldView(value=7, tier=H),
    }
    init = Predicate(atoms=[
        Atom(name="coin_count", comparator=">=", literal=5),   # H -> omitted
        Atom(name="star_count", comparator=">=", literal=1),
        Atom(name="door_open", comparator="is_true", args=["n00007"]),
        Atom(name="at_node", comparator="is_true", args=["n00007"]),
    ])
    key = bucket_of("servo_approach", "v2.1", "WORLD", None, "n00007",
                    init, fields)
    assert key == ("b1|o=servo_approach|v=2|s=WORLD|c=-|p=n00007"
                   "|q=at_node(n00007):is_true::T"
                   "&door_open(n00007):is_true::F"
                   "&star_count:>=:1:T"), key
    # deterministic: reversed atom order + a duplicate -> identical key
    init2 = Predicate(atoms=list(reversed(init.atoms)) + [init.atoms[1]])
    assert bucket_of("servo_approach", "v2.1", "WORLD", None, "n00007",
                     init2, fields) == key
    # no initiation / nothing VERIFIED -> empty q; course int; no place
    key2 = bucket_of("menu_escape", 4, "TITLE", 1, None, None, fields)
    assert key2 == "b1|o=menu_escape|v=4|s=TITLE|c=1|p=-|q=", key2
    only_h = Predicate(atoms=[init.atoms[0]])
    key3 = bucket_of("menu_escape", 4, "TITLE", 1, None, only_h, fields)
    assert key3 == key2
    for bad in (
        dict(option_id="bad|id", option_version=1, screen="WORLD",
             course=None, place_tag=None),
        dict(option_id="ok", option_version=1, screen="WOR LD",
             course=None, place_tag=None),
        dict(option_id="ok", option_version=1, screen="WORLD",
             course=1.5, place_tag=None),
        dict(option_id="ok", option_version=1, screen="WORLD",
             course=True, place_tag=None),
        dict(option_id="ok", option_version=1, screen="WORLD",
             course=None, place_tag="n=7"),
    ):
        try:
            bucket_of(initiation=None, fields={}, **bad)
            raise AssertionError(f"accepted {bad}")
        except BucketKeyError:
            pass


def test_parse_bucket_key() -> None:
    fields = {
        field_key("at_node", ["n00007"]): FieldView(value=True, tier=V),
        field_key("star_count"): FieldView(value=3, tier=V),
        field_key("screen"): FieldView(value="WORLD", tier=V),
        field_key("health"): FieldView(value=2.5, tier=V),
        field_key("stage", [2]): FieldView(value=True, tier=V),
    }
    init = Predicate(atoms=[
        Atom(name="at_node", comparator="is_true", args=["n00007"]),
        Atom(name="star_count", comparator=">=", literal=1),
        Atom(name="screen", comparator="==", literal="WORLD"),
        Atom(name="health", comparator="<=", literal=2.5),
        Atom(name="stage", comparator="is_verified_true", args=[2]),
    ])
    key = bucket_of("doorpush_commit", "1.2", "WORLD", 0, "n00012",
                    init, fields)
    got = parse_bucket_key(key)
    assert got["bucket_of_version"] == BUCKET_OF_VERSION == 1
    assert got["option_id"] == "doorpush_commit"
    assert got["version_major"] == 1
    assert got["screen"] == "WORLD"
    assert got["course"] == 0
    assert got["place_tag"] == "n00012"
    by_name = {(a["name"], tuple(a["args"])): a for a in got["atoms"]}
    assert by_name[("at_node", ("n00007",))]["truth"] == TRUE
    assert by_name[("at_node", ("n00007",))]["literal"] is None
    assert by_name[("star_count", ())]["literal"] == 1
    assert isinstance(by_name[("star_count", ())]["literal"], int)
    assert by_name[("screen", ())]["literal"] == "WORLD"
    assert by_name[("health", ())]["literal"] == 2.5
    assert isinstance(by_name[("health", ())]["literal"], float)
    assert by_name[("stage", (2,))]["args"] == [2]      # int arg, typed
    assert by_name[("stage", (2,))]["comparator"] == "is_verified_true"
    # empty-q key parses to no atoms; course/place null markers
    got2 = parse_bucket_key("b1|o=menu_escape|v=4|s=TITLE|c=-|p=-|q=")
    assert got2["atoms"] == [] and got2["course"] is None \
        and got2["place_tag"] is None
    for bad in (
        "b2|o=x|v=1|s=W|c=-|p=-|q=",          # wrong bucket_of version
        "b1|o=x|v=1|s=W|c=-|p=-",             # missing part
        "b1|x=x|v=1|s=W|c=-|p=-|q=",          # wrong tag order
        "b1|o=x|v=one|s=W|c=-|p=-|q=",        # non-numeric major
        "b1|o=x|v=1|s=W|c=-|p=-|q=alive:is_true:",     # short atom token
        "b1|o=x|v=1|s=W|c=-|p=-|q=alive:is_true::X",   # bad truth token
        "b1|o=x|v=1|s=W|c=-|p=-|q=alive:!=:1:T",       # bad comparator
    ):
        try:
            parse_bucket_key(bad)
            raise AssertionError(f"parsed malformed key {bad!r}")
        except BucketKeyError:
            pass


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok {name}")
    print("all buckets tests pass")
