"""Golden tests — elicit.py G3-PRIOR scoring rubric (3d).

The rubric is pure-mechanical and fully testable without a VLM;
these pin extraction, per-category scoring, the failed-call law,
and the K4 rule math.

Run: .venv/Scripts/python.exe scripts/core/tests/test_elicit.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from elicit import (  # noqa: E402
    extract_json, k4_verdict, score_reply, template_hash,
)

EYE = {"kind": "eye_event", "event": "TRANSITION"}
SCR = {"kind": "screen_state", "screen": "WORLD"}
HUD = {"kind": "hud_threshold", "counter": "star_count",
       "comparator": ">=", "value": 1}


def test_extract_json() -> None:
    obj = {"stages": [1]}
    assert extract_json(f"```json\n{json.dumps(obj)}\n```") == obj
    assert extract_json(f"Sure! Here: {json.dumps(obj)} hope that "
                        "helps") == obj
    assert extract_json("no json here") is None
    assert extract_json("{broken: ]") is None
    print("ok test_extract_json")


def test_chain_scoring() -> None:
    good = {"stages": [{"goal": "reach the far doorway",
                        "terminal": EYE},
                       {"goal": "collect the shiny object",
                        "terminal": HUD}]}
    assert score_reply("chain", json.dumps(good))[0]["usable"]
    one = {"stages": [{"goal": "x", "terminal": EYE}]}
    assert not score_reply("chain", json.dumps(one))[0]["usable"]
    bad_t = {"stages": [{"goal": "a", "terminal": EYE},
                        {"goal": "b",
                         "terminal": {"kind": "eye_event",
                                      "event": "WIN"}}]}
    assert not score_reply("chain", json.dumps(bad_t))[0]["usable"]
    long_goal = {"stages": [{"goal": "g" * 121, "terminal": EYE},
                            {"goal": "b", "terminal": SCR}]}
    assert not score_reply("chain",
                           json.dumps(long_goal))[0]["usable"]
    assert score_reply("chain", "garbage") == \
        [{"usable": False, "reason": "no JSON"}]
    print("ok test_chain_scoring")


def test_hypothesis_scoring() -> None:
    obj = {"hypotheses": [
        {"cause": "touch the tall door", "effect": EYE},
        {"cause": "fall from height", "effect": {"kind": "bogus"}},
        {"cause": "", "effect": SCR}]}
    items = score_reply("hypothesis", json.dumps(obj))
    assert [i["usable"] for i in items] == [True, False, False]
    assert not score_reply("hypothesis",
                           json.dumps({"hypotheses": []}))[0]["usable"]
    print("ok test_hypothesis_scoring")


def test_sketch_scoring() -> None:
    good = {"sketches": [{"steps": [
        {"do": "chunk", "ref": "walk0", "params": None,
         "when": None, "repeat": 2},
        {"do": "edge", "ref": "A",
         "params": {"press": {"type": "edge_frame_offset",
                              "value": 1}},
         "when": None, "repeat": 1}]}]}
    items = score_reply("sketch", json.dumps(good))
    assert items[0]["usable"] and items[0]["n_steps"] == 2
    macro = {"sketches": [{"steps": [
        {"do": "macro", "ref": "spin_move", "params": None,
         "when": None, "repeat": 1}]}]}
    it = score_reply("sketch", json.dumps(macro))[0]
    assert not it["usable"] and "vocab" in it["reason"]
    lossy = {"sketches": [{"steps": [
        {"do": "chunk", "ref": "walk0", "params": None,
         "when": None, "repeat": 1, "note": "extra"}]}]}
    assert not score_reply("sketch", json.dumps(lossy))[0]["usable"]
    print("ok test_sketch_scoring")


def test_failed_call_law_and_k4() -> None:
    # a failed call contributes exactly one unusable item
    assert score_reply("sketch", "nope") == \
        [{"usable": False, "reason": "no JSON"}]
    v = k4_verdict([True] * 5 + [False] * 5)
    assert v["usable_fraction"] == 0.5 and not v["K4_FIRED"]
    v = k4_verdict([True] * 4 + [False] * 5)
    assert v["K4_FIRED"]
    v = k4_verdict([])
    assert v["K4_FIRED"] and v["n_items"] == 0
    print("ok test_failed_call_law_and_k4")


def test_template_hash_stable() -> None:
    assert template_hash("abc") == template_hash("abc")
    assert template_hash("abc") != template_hash("abd")
    assert len(template_hash("abc")) == 16
    print("ok test_template_hash_stable")


def test_route_chain_scoring() -> None:
    """Rule-6 golden for score_route_chain — pins every template
    rule against its NEAREST WRONG NEIGHBOUR (runs before any route
    elicitation consumed the scorer)."""
    from elicit import score_route_chain
    trans = {"kind": "eye_event", "event": "TRANSITION"}
    star = {"kind": "eye_event", "event": "STAR"}
    loco = {"goal": "walk to the tall doorway",
            "dialect": "LOCOMOTION", "frame_hint": 1,
            "terminal": trans, "transition_style": "BLACK_CUT"}
    inter = {"goal": "push the wooden crate",
             "dialect": "INTERACTION", "frame_hint": 3,
             "terminal": trans, "transition_style": "OTHER"}
    out = {"goal": "finish the level", "dialect": "OUTCOME",
           "frame_hint": None, "terminal": star,
           "transition_style": None}
    good = {"stages": [loco, inter, out]}
    assert score_route_chain(good, 6)[0]["usable"]
    assert score_route_chain(good, 6)[0]["n_stages"] == 3
    # nearest wrong neighbours, one mutation each:
    two = {"stages": [loco, out]}                 # count < 3
    assert not score_route_chain(two, 6)[0]["usable"]
    bad_d = {"stages": [dict(loco, dialect="MOVE"), inter, out]}
    assert not score_route_chain(bad_d, 6)[0]["usable"]
    no_hint = {"stages": [dict(loco, frame_hint=None), inter, out]}
    assert not score_route_chain(no_hint, 6)[0]["usable"]
    oob = {"stages": [dict(loco, frame_hint=6), inter, out]}
    assert not score_route_chain(oob, 6)[0]["usable"]
    bool_hint = {"stages": [dict(loco, frame_hint=True), inter, out]}
    assert not score_route_chain(bool_hint, 6)[0]["usable"]
    # OUTCOME may omit the hint (good) but a style on a
    # non-transition terminal is illegal:
    styled_out = {"stages": [loco, inter,
                             dict(out, transition_style="OTHER")]}
    assert not score_route_chain(styled_out, 6)[0]["usable"]
    # a TRANSITION terminal without a style is the conflation
    # neighbour (the r2 defect shape):
    no_style = {"stages": [dict(loco, transition_style=None),
                           inter, out]}
    assert not score_route_chain(no_style, 6)[0]["usable"]
    bad_style = {"stages": [dict(loco, transition_style="CUT"),
                            inter, out]}
    assert not score_route_chain(bad_style, 6)[0]["usable"]
    print("ok test_route_chain_scoring")


def test_referent_scoring() -> None:
    """S18 item 1 golden (rule 6: BEFORE the run). The nearest
    wrong neighbours pinned: a verb-led name (the r3 defect shape —
    an action phrase as a class), a stage covered by TWO referents
    (fragmentation), a missing non-outcome stage, a verb-led
    per-stage phrase."""
    from elicit import (referent_partition, score_referents,
                        select_referent_call)

    non_outcome = frozenset({0, 1, 2, 3, 4})
    good = {"referents": [
        {"name": "the long corridor", "stages": [0]},
        {"name": "the wide room", "stages": [1]},
        {"name": "the framed picture", "stages": [2, 3],
         "per_stage_phrase": {"2": "the picture",
                              "3": "the framed picture"}},
        {"name": "the dark ball", "stages": [4]}]}
    assert score_referents(good, non_outcome, 6)[0]["usable"]
    # outcome-only entry is legal (never minted by the ingester)
    with_out = {"referents": good["referents"]
                + [{"name": "the gold token", "stages": [5]}]}
    assert score_referents(with_out, non_outcome, 6)[0]["usable"]
    # verb-led name = the r3 action-phrase-as-class neighbour
    verb = {"referents": [dict(good["referents"][0],
                               name="reach the corridor")]
            + good["referents"][1:]}
    assert not score_referents(verb, non_outcome, 6)[0]["usable"]
    # one stage in two referents = fragmentation neighbour
    dup = {"referents": good["referents"]
           + [{"name": "the picture frame", "stages": [2]}]}
    assert not score_referents(dup, non_outcome, 6)[0]["usable"]
    # missing non-outcome coverage
    short = {"referents": good["referents"][:3]}
    assert not score_referents(short, non_outcome, 6)[0]["usable"]
    # verb-led per-stage phrase
    vp = {"referents": [dict(good["referents"][2],
                             per_stage_phrase={"2": "enter it"})]
          + [good["referents"][0], good["referents"][1],
             good["referents"][3]]}
    assert not score_referents(vp, non_outcome, 6)[0]["usable"]
    # out-of-range stage ref
    oor = {"referents": good["referents"][:3]
           + [{"name": "the dark ball", "stages": [4, 9]}]}
    assert not score_referents(oor, non_outcome, 6)[0]["usable"]
    assert referent_partition(with_out, non_outcome) == frozenset({
        frozenset({0}), frozenset({1}), frozenset({2, 3}),
        frozenset({4})})

    def row(call, obj):
        items = ([{"usable": False, "reason": "no JSON"}]
                 if obj is None
                 else score_referents(obj, non_outcome, 6))
        part = (referent_partition(obj, non_outcome)
                if items[0]["usable"] else frozenset())
        return ({"call": call, "items": items}, part)

    split = {"referents": [
        {"name": "the long corridor", "stages": [0]},
        {"name": "the wide room", "stages": [1]},
        {"name": "the framed picture", "stages": [2]},
        {"name": "the picture doorway", "stages": [3]},
        {"name": "the dark ball", "stages": [4]}]}
    # modal partition wins (good-shape twice vs split once);
    # unusable calls never vote
    scored = [row(0, split), row(1, good), row(2, None),
              row(3, good)]
    rep, part, hist = select_referent_call(scored)
    assert rep["call"] == 1
    assert frozenset({2, 3}) in part
    assert hist[str(sorted(sorted(x) for x in part))] == 2
    # tie -> earliest usable call's partition
    scored = [row(0, split), row(1, good)]
    rep, part, _h = select_referent_call(scored)
    assert rep["call"] == 0 and frozenset({2, 3}) not in part
    print("ok test_referent_scoring")


if __name__ == "__main__":
    test_extract_json()
    test_chain_scoring()
    test_hypothesis_scoring()
    test_sketch_scoring()
    test_failed_call_law_and_k4()
    test_template_hash_stable()
    test_route_chain_scoring()
    test_referent_scoring()
    print("all elicit tests pass")
