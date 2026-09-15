import base64
from types import SimpleNamespace

import numpy as np
import pytest

from couch.teacher import prompts
from couch.teacher.client import Reply, decode, encode
from couch.teacher.grounding import accepted, menu_messages, messages, refine, semantic_label
from couch.teacher.schema import valid


def reply(visible=True, box=None, ok=True):
    return Reply(
        "raw", dict(visible=visible, description="visible appearance", box_2d=box), ok, "stop", 20, 10, 1.2, False
    )


def test_grounding_request_sees_only_unmarked_current_and_target():
    jpeg = encode(np.full((240, 320, 3), 64, np.uint8))
    request = messages(jpeg, "arched entrance")
    assert len(request) == 1 and request[0]["role"] == "user"
    image, prompt = request[0]["content"]
    raw = base64.b64decode(image["image_url"]["url"].split(",", 1)[1])
    assert decode(raw).shape == (960, 1280, 3)
    assert np.ptp(decode(raw)) == 0
    assert "arched entrance" in prompt["text"]
    assert "outside the image or hidden" in prompt["text"]


@pytest.mark.parametrize("visible,box", [(False, None), (True, [100, 200, 400, 500])])
def test_grounding_schema_has_explicit_absence(visible, box):
    assert valid("GROUND", reply(visible, box).obj)


@pytest.mark.parametrize("box", [None, [200, 100, 200, 300], [100, 300, 200, 100], [-1, 0, 100, 100]])
def test_grounding_rejects_invalid_extent(box):
    assert not accepted(reply(box=box))


@pytest.mark.parametrize("result", [reply(False), reply(True, [100, 200, 400, 500], ok=False)])
def test_grounding_failure_does_not_keep_unverified_target(result):
    js = dict(targets=[dict(label="entrance", cell="D3")], contract=dict(action="keep"))
    client = SimpleNamespace(chat=lambda *_: result)
    updated, records = refine(client, js, encode(np.zeros((24, 32, 3), np.uint8)), {})
    assert updated["targets"] == [] and not records[0]["accepted"]
    assert js["targets"][0]["cell"] == "D3"


def test_grounding_replaces_som_primary_and_retains_full_evidence():
    result = reply(True, [100, 200, 400, 500])
    calls = []

    def chat(*args):
        calls.append(args)
        return result

    js = dict(targets=[dict(label="entrance", cell="D3"), dict(label="tree", cell="A1")])
    updated, records = refine(SimpleNamespace(chat=chat), js, encode(np.zeros((24, 32, 3), np.uint8)), {})
    assert updated["targets"] == [dict(label="entrance", box_2d=[100, 200, 400, 500])]
    assert calls[0][1] == "GROUND" and len(calls) == 1
    assert records[0]["messages"] == calls[0][0]
    assert records[0]["reply"]["text"] == "raw"
    assert records[0]["reply"]["seconds"] == 1.2
    assert len(records[0]["source_sha256"]) == 64


def test_grounding_keep_without_new_box_makes_no_query():
    js = dict(targets=[], contract=dict(action="keep"))
    updated, records = refine(None, js, b"", {})
    assert updated == js and records == []


def test_current_only_live_preserves_intent_without_stale_visual_context():
    jpeg = encode(np.full((240, 320, 3), 64, np.uint8))
    ctx = dict(
        brief="test objective",
        controls="test controls",
        hud="test HUD",
        done=["verified success"],
        active="test active goal",
        narrative="STALE_NARRATIVE",
        stats="STALE_STATS",
        thumbs=[(1, jpeg)],
        clip=[jpeg] * 6,
        failure_clips=[[jpeg] * 3],
        stuck=True,
        current=jpeg,
        current_only=True,
        current_image_tokens=560,
    )
    request = prompts.messages("LIVE", ctx)
    content = request[1]["content"]
    texts = " ".join(p["text"] for p in content if p["type"] == "text")
    assert len([p for p in content if p["type"] == "image_url"]) == 1
    assert "STALE_NARRATIVE" not in texts and "STALE_STATS" not in texts
    assert all(s in texts for s in ("test objective", "test controls", "verified success", "test active goal"))
    assert "an earlier menu instruction is not evidence" in texts
    assert "one current frame" in request[0]["content"]


def test_default_live_retains_clip_narrative_and_thumbnails():
    jpeg = encode(np.full((24, 32, 3), 64, np.uint8))
    ctx = dict(
        brief="brief",
        controls="controls",
        hud="HUD",
        done=[],
        active="",
        narrative="NARRATIVE",
        stats="stats",
        thumbs=[(1, jpeg)],
        clip=[jpeg] * 6,
        current=jpeg,
    )
    content = prompts.live(ctx)
    assert len([p for p in content if p["type"] == "image_url"]) == 8
    assert any(p.get("text") == "Narrative: NARRATIVE" for p in content)


@pytest.mark.parametrize("visible,text", [(False, None), (True, "Continue")])
def test_menu_schema_and_independent_current_image(visible, text):
    assert valid("MENU_VISIBLE", dict(visible=visible, text=text))
    request = menu_messages(encode(np.zeros((24, 32, 3), np.uint8)))
    assert len(request) == 1 and len(request[0]["content"]) == 2
    assert request[0]["content"][0]["type"] == "image_url"
    assert "Transcribe one short line exactly" in request[0]["content"][1]["text"]


@pytest.mark.parametrize("keep", [False, True])
def test_absent_menu_suppresses_macro_without_rewriting_goal(keep):
    calls = []
    response = Reply("raw", dict(visible=False, text=None), True, "stop", 20, 10, 1.2, False)
    client = SimpleNamespace(chat=lambda *args: calls.append(args) or response)
    contract = dict(action="keep") if keep else dict(action="new", type="menu", success=dict(type="menu_cleared"))
    js = dict(contract=contract, macro=[dict(control="button", value="tap", ms=100)])
    updated, records = refine(
        client,
        js,
        encode(np.zeros((24, 32, 3), np.uint8)),
        dict(menu_check=True),
        active=dict(type="menu") if keep else None,
    )
    assert calls[0][1] == "MENU_VISIBLE" and len(calls) == 1
    assert updated["contract"] == js["contract"] and updated["macro"] is None
    assert js["macro"] and records[0]["explicit_absence"] and not records[0]["accepted"]
    assert records[0]["kind"] == "MENU_VISIBLE" and "label" not in records[0]


@pytest.mark.parametrize(
    "ok,visible,text,expected", [(True, True, "Continue", True), (False, False, None, False), (True, True, "", False)]
)
def test_menu_present_and_unknown_remain_distinct(ok, visible, text, expected):
    response = Reply("raw", dict(visible=visible, text=text), ok, "stop", 20, 10, 1.2, False)
    js = dict(contract=dict(action="new", type="menu"), macro=[dict(control="button", value="tap", ms=100)])
    updated, records = refine(
        SimpleNamespace(chat=lambda *_: response), js, encode(np.zeros((24, 32, 3), np.uint8)), dict(menu_check=True)
    )
    assert updated == js
    assert records[0]["accepted"] == expected and not records[0]["explicit_absence"]


@pytest.mark.parametrize(
    "label", ["A1", "d2", "(D2)", "cell D2", "D 2", "B1/C2", "A1 and D2", "[30,40,99,200]", "", None]
)
def test_coordinate_or_missing_label_is_not_negative_visibility_supervision(label):
    assert not semantic_label(label)
    calls = []
    js = dict(
        contract=dict(action="keep"),
        targets=[dict(label=label, cell="D2")],
        macro=[dict(control="button", value="tap", ms=100)],
    )
    updated, records = refine(SimpleNamespace(chat=lambda *args: calls.append(args)), js, b"exact source", {})
    assert not calls and updated["targets"] == [] and updated["macro"] is None
    assert records[0]["kind"] == "GROUND_LABEL" and not records[0]["accepted"]
    assert records[0]["reply"]["obj"] is None and not records[0]["reply"]["ok"]
    assert records[0]["reply"]["finish"] == "not_requested"
    assert all(r["kind"] != "GROUND" for r in records)
    assert "name the object" in records[0]["reason"] and js["macro"]


@pytest.mark.parametrize("label", ["arched entrance", "A1 entrance", "green island shore", "door 2", "入口"])
def test_semantic_object_labels_remain_usable(label):
    assert semantic_label(label)


def test_live_label_is_object_name_and_cell_is_coordinate():
    jpeg = encode(np.zeros((24, 32, 3), np.uint8))
    ctx = dict(brief="brief", controls="", hud="", done=[], active="", current=jpeg, current_only=True, som=True)
    line = prompts.live(ctx)[-1]["text"]
    assert "label is a short object noun phrase" in line
    assert "coordinates only in cell or box_2d, never in label" in line
