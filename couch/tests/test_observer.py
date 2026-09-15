import copy
import hashlib
import json
from unittest.mock import Mock

import pytest

from couch.adapter.base import ActionSpec
from couch.teacher.client import Reply
from couch.teacher.observer import eligible, mechanics_schema, query
from couch.teacher.schema import valid


def inputs():
    spec = ActionSpec([("travel", "grid", 25), ("keys", "tap_hold", 1)], dict(keys=["Leap"]))
    jpeg = b"exact source image"
    record = dict(
        source_t=17,
        source_sha256=hashlib.sha256(jpeg).hexdigest(),
        model="frozen vision",
        revision="fixed",
        caption_sha256="fixed captions",
        frame=dict(
            captions=["near obstacle", "moving", "unclear"],
            roles=["physical", "physical", "unclear"],
            logits=[2.0, 0.0, -1.0],
        ),
        crops=[],
    )
    ctx = dict(
        current=jpeg,
        brief="Reach the visible objective.",
        motor_history=[dict(goal="discard old target", actions="0.5s: travel=forward", result="same")],
        narrative="discard old route",
    )
    compact = dict(
        hypothesis="A short combined movement may clear the obstacle.",
        goal="Test movement over the visible obstacle.",
        criterion="The character visibly moves beyond the obstacle in the screenshots.",
        macro=[dict(control="travel", value="forward", ms=500, **{"with": [dict(control="Leap", value="tap")]})],
    )
    reply = Reply(json.dumps(compact), compact, True, "stop", 31, 19, 0.5, False)
    return spec, record, ctx, reply


def test_compact_adapter_schema_and_live_conversion_preserve_source_and_raw_reply():
    spec, record, ctx, raw = inputs()
    client = Mock()
    client.chat.return_value = raw
    reply, audit = query(client, record, ctx, spec)
    assert reply.ok and valid("LIVE", reply.obj)
    assert reply.text == raw.text and audit["reply"]["obj"] == raw.obj
    assert audit["observation"] is record
    assert reply.obj["contract"]["type"] == "navigate"
    assert reply.obj["contract"]["success"]["type"] == "teacher_verify"
    assert reply.obj["progress"] == reply.obj["damage"] == "none"
    assert reply.obj["targets"] == [] and reply.obj["narrative_delta"] == {}
    assert reply.obj["macro"] == raw.obj["macro"]
    prompt = json.dumps(audit["messages"])
    assert "discard old" not in prompt and "0.5s: travel=forward" in prompt
    assert "sigmoid" not in prompt and "score changes" in prompt
    assert client.chat.call_args.kwargs == dict(thinking=True)


@pytest.mark.parametrize("control,value", [("travel", "tap"), ("Leap", "forward"), ("A", "hold")])
def test_schema_rejects_controls_or_values_not_in_adapter(control, value):
    spec, record, ctx, raw = inputs()
    raw.obj["macro"][0].update(control=control, value=value)
    assert not valid("LIVE", raw.obj, mechanics_schema(spec))
    client = Mock()
    client.chat.return_value = raw
    reply, audit = query(client, record, ctx, spec)
    assert not reply.ok and reply.finish == "mechanics_decode"
    assert reply.text == raw.text and "error" in audit


def test_duplicate_factor_rejected_and_failed_reply_preserved():
    spec, record, ctx, raw = inputs()
    raw.obj["macro"][0]["with"] = [dict(control="travel", value="back")]
    client = Mock()
    client.chat.return_value = raw
    reply, audit = query(client, record, ctx, spec)
    assert not valid("LIVE", raw.obj, mechanics_schema(spec))
    assert not reply.ok and "invalid compact controller schema" in audit["error"]
    failed = Reply("raw failure", None, False, "aborted", 2, 0, 0.1, True)
    client.chat.return_value = failed
    assert query(client, record, ctx, spec)[0] is failed


def test_exact_source_and_margin_gate():
    spec, record, ctx, raw = inputs()
    assert eligible(record)
    dialogue = copy.deepcopy(record)
    dialogue["frame"]["roles"][0] = "dialogue"
    assert not eligible(dialogue)
    weak = copy.deepcopy(record)
    weak["frame"]["logits"] = [0.1, 0.0, -1.0]
    assert not eligible(weak)
    weak["frame"]["logits"] = [0.1, 0.0, 3.0]
    assert not eligible(weak)
    weak["frame"]["logits"][0] = float("nan")
    assert not eligible(weak)
    ctx["current"] += b"changed"
    client = Mock()
    reply, audit = query(client, record, ctx, spec)
    assert not reply.ok and reply.finish == "observer_source"
    assert not client.chat.called and audit["observation"] is record


def test_tri_control_values_follow_adapter_factor_kind():
    spec = ActionSpec([("triggers", "tri", 1)], dict(triggers=["Squeeze"]))
    schema = mechanics_schema(spec)
    _, _, _, raw = inputs()
    raw.obj["macro"][0] = dict(control="Squeeze", value="half", ms=500, **{"with": []})
    assert valid("LIVE", raw.obj, schema)
    raw.obj["macro"][0]["value"] = "tap"
    assert not valid("LIVE", raw.obj, schema)
