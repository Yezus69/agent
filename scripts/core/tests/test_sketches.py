"""Golden tests — sketches.py §17.8 IR + parser + family check.

Run: .venv/Scripts/python.exe scripts/core/tests/test_sketches.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sketches import (  # noqa: E402
    ParamSlot, Sketch, SketchStep, SketchValidationError, parse_sketch,
    sketch_family_ready,
)

SOURCE = {"session": "s-001", "template_hash": "th-abc123",
          "frames": ["b1/t000100.jpg", "b1/t000120.jpg"]}
CONTACT = {"kind": "eye_event", "event": "contact"}


def _step(kind="chunk", ref="walk0", params=(), when=None, repeat=1):
    return SketchStep(primitive_kind=kind, primitive_ref=ref,
                      params=list(params), event_condition=when,
                      repeat=repeat)


def _edge(button="A", offset_value=None, lo=0, hi=2):
    slot = ParamSlot(name="press", slot_type="edge_frame_offset",
                     value=offset_value,
                     low=None if offset_value is not None else lo,
                     high=None if offset_value is not None else hi)
    return _step(kind="edge", ref=button, params=[slot])


def _sketch(sketch_id="sk0001", body=None, **kw):
    return Sketch(sketch_id=sketch_id, maneuver_ref="op0001",
                  source=dict(SOURCE),
                  body=body or [_step(), _edge()], **kw)


def test_param_slot_validation() -> None:
    ParamSlot(name="hold", slot_type="hold_duration", value=4)
    ParamSlot(name="spd", slot_type="approach_speed", low=0.0, high=2.5)
    ParamSlot(name="ang", slot_type="approach_angle", value=-90.0,
              low=-180.0, high=180.0)
    ParamSlot(name="pos", slot_type="approach_position",
              value=[0.5, 0.8])
    for bad in (
        dict(name="x", slot_type="mana", value=1),         # unknown type
        dict(name="x y", slot_type="hold_duration", value=1),
        dict(name="x", slot_type="hold_duration"),         # no value/bounds
        dict(name="x", slot_type="hold_duration", low=1),  # half bounds
        dict(name="x", slot_type="hold_duration", value=0),
        dict(name="x", slot_type="hold_duration", value=2.5),
        dict(name="x", slot_type="edge_frame_offset", value=3),  # 0..2
        dict(name="x", slot_type="edge_frame_offset", value=True),
        dict(name="x", slot_type="approach_speed", value=-1.0),
        dict(name="x", slot_type="approach_angle",
             value=float("inf")),
        dict(name="x", slot_type="approach_position", value=[0.5]),
        dict(name="x", slot_type="approach_position", value=[0.5, 1.2]),
        dict(name="x", slot_type="hold_duration", low=5, high=2),
        dict(name="x", slot_type="approach_position",
             low=[0.4, 0.4], high=[0.5, 0.3]),             # elementwise
    ):
        try:
            ParamSlot(**bad)
            raise AssertionError(f"accepted bad slot {bad}")
        except SketchValidationError:
            pass


def test_step_validation() -> None:
    _step(ref="ljump3")                       # real chunk vocabulary
    _step(kind="macro", ref="skill.approach0")
    _step(when={"kind": "screen_state", "screen": "WORLD"})
    _step(when={"kind": "hud_threshold", "counter": "star_count",
                "comparator": ">=", "value": 1})
    _step(repeat={"until": dict(CONTACT)})
    for bad in (
        dict(kind="spell", ref="walk0"),
        dict(ref="moonwalk"),                              # unknown chunk
        dict(kind="edge", ref="START"),        # MenuPolicy's, not an edge
        dict(kind="macro", ref="bad ref"),
        dict(when={"kind": "eye_event"}),
        dict(when={"kind": "eye_event", "event": "contact",
                   "extra": 1}),
        dict(when={"kind": "screen_state", "screen": "LOBBY"}),
        dict(when={"kind": "hud_threshold", "counter": "score",
                   "comparator": ">=", "value": 1}),
        dict(when={"kind": "hud_threshold", "counter": "star_count",
                   "comparator": "==", "value": 1}),
        dict(repeat=0),
        dict(repeat=True),
        dict(repeat={"until": {"kind": "nope"}}),
        dict(repeat={"until": dict(CONTACT), "times": 2}),
    ):
        try:
            _step(**bad)
            raise AssertionError(f"accepted bad step {bad}")
        except SketchValidationError:
            pass
    # §8.1 edge law: exactly one edge_frame_offset, edge-only
    _edge("A")                                             # ok
    for bad_step in (
        lambda: _step(kind="edge", ref="A"),               # no offset
        lambda: SketchStep(
            primitive_kind="edge", primitive_ref="A",
            params=[ParamSlot(name="a", slot_type="edge_frame_offset",
                              value=0),
                    ParamSlot(name="b", slot_type="edge_frame_offset",
                              value=1)]),                  # two offsets
        lambda: _step(params=[ParamSlot(
            name="press", slot_type="edge_frame_offset", value=0)]),
        lambda: SketchStep(
            primitive_kind="chunk", primitive_ref="walk0",
            params=[ParamSlot(name="h", slot_type="hold_duration",
                              value=2),
                    ParamSlot(name="h", slot_type="hold_duration",
                              value=3)]),                  # dup names
    ):
        try:
            bad_step()
            raise AssertionError("accepted bad step")
        except SketchValidationError:
            pass


def test_sketch_validation_and_roundtrip() -> None:
    s = _sketch(body=[
        _step(ref="walk2", params=[ParamSlot(
            name="hold", slot_type="hold_duration", low=2, high=8)],
            repeat=3),
        _edge("A"),
        _step(kind="macro", ref="servo.approach",
              when={"kind": "screen_state", "screen": "WORLD"},
              repeat={"until": dict(CONTACT)}),
    ])
    s2 = Sketch.from_row(json.loads(json.dumps(s.to_row())))
    assert s2 == s and s2.parse_warnings == []
    assert isinstance(s2.body[0].params[0], ParamSlot)
    # THE §17.8 LAW: non-empty parse_warnings never constructs
    try:
        _sketch(parse_warnings=["dropped a step"])
        raise AssertionError("accepted lossy sketch")
    except SketchValidationError:
        pass
    try:
        _sketch(sketch_id="bad id")
        raise AssertionError("accepted bad sketch_id")
    except SketchValidationError:
        pass
    try:
        Sketch(sketch_id="sk1", maneuver_ref="op1", source=dict(SOURCE),
               body=[])
        raise AssertionError("accepted empty body")
    except SketchValidationError:
        pass
    for bad_src in ({}, {"session": "s", "template_hash": "h",
                         "frames": []},
                    {"session": "s", "template_hash": "h"},
                    {"session": "", "template_hash": "h",
                     "frames": ["f"]}):
        try:
            Sketch(sketch_id="sk1", maneuver_ref="op1",
                   source=bad_src, body=[_step()])
            raise AssertionError(f"accepted source {bad_src}")
        except SketchValidationError:
            pass


def test_parser_clean() -> None:
    raw = {"steps": [
        {"do": "chunk", "ref": "walk2",
         "params": {"hold": {"type": "hold_duration", "low": 2,
                             "high": 8}},
         "repeat": 3},
        {"do": "edge", "ref": "A",
         "params": {"press": {"type": "edge_frame_offset", "low": 0,
                              "high": 2}},
         "when": {"kind": "eye_event", "event": "contact"}},
        {"do": "macro", "ref": "servo.approach",
         "repeat": {"until": {"kind": "screen_state",
                              "screen": "WORLD"}}},
    ]}
    res = parse_sketch(raw, "sk0001", "op0001", dict(SOURCE))
    assert res.issues == [] and res.sketch is not None
    s = res.sketch
    assert s.parse_warnings == []
    assert [st.primitive_kind for st in s.body] == ["chunk", "edge",
                                                    "macro"]
    assert s.body[0].params[0].low == 2 and s.body[0].repeat == 3
    assert s.body[1].event_condition["event"] == "contact"
    assert s.body[2].repeat == {"until": {"kind": "screen_state",
                                          "screen": "WORLD"}}
    assert Sketch.from_row(json.loads(json.dumps(s.to_row()))) == s


def test_parser_lossy_is_illegal() -> None:
    base = {"do": "chunk", "ref": "walk0"}
    for raw, want in (
        ({"steps": [dict(base, comment="then jump!")]},
         "silently-droppable"),                       # unknown step key
        ({"steps": [dict(base, ref="moonwalk")]}, "unknown chunk"),
        ({"steps": [dict(base, params={"h": {"type": "mana",
                                             "value": 1}})]},
         "unknown slot type"),
        ({"steps": [dict(base, params={"h": {"kind": "x"}})]},
         "unmappable param"),
        ({"steps": [base], "notes": "be quick"}, "top-level"),
        ({"steps": ["press a"]}, "mapping"),
        ({}, "no steps"),
    ):
        res = parse_sketch(raw, "sk0002", "op0001", dict(SOURCE))
        assert res.sketch is None, f"partial sketch for {raw}"
        assert res.issues, f"no issues for {raw}"
        assert any(want in i["reason"] for i in res.issues), \
            (raw, want, res.issues)
    # issues accumulate with step indices; still no partial sketch
    res = parse_sketch(
        {"steps": [dict(base, ref="moonwalk"),
                   base,
                   dict(base, comment="x")]},
        "sk0003", "op0001", dict(SOURCE))
    assert res.sketch is None
    assert [i["step_index"] for i in res.issues] == [0, 2]


def test_family_ready() -> None:
    a = _sketch("sk0001", body=[_step(ref="walk0")])
    b = _sketch("sk0002", body=[_step(ref="walk4")])
    c = _sketch("sk0003", body=[_step(ref="jump2"), _edge("A")])
    fam = sketch_family_ready([a, b, c])
    assert fam == {"maneuver_ref": "op0001", "n_sketches": 3,
                   "n_distinct": 3, "k_min": 3, "ready": True}
    assert not sketch_family_ready([a, b])["ready"]
    # identical bodies are ONE search point (D13)
    dup = _sketch("sk0004", body=[_step(ref="walk0")])
    fam2 = sketch_family_ready([a, b, dup])
    assert fam2["n_distinct"] == 2 and not fam2["ready"]
    for bad in (
        [],
        [a, Sketch(sketch_id="sk9", maneuver_ref="op0002",
                   source=dict(SOURCE), body=[_step()])],
        [a, _sketch("sk0001", body=[_step(ref="walk7")])],  # dup id
    ):
        try:
            sketch_family_ready(bad)
            raise AssertionError(f"accepted family {bad}")
        except SketchValidationError:
            pass


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok {name}")
    print("all sketches tests pass")
