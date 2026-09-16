from copy import deepcopy

import pytest

from couch.teacher import prompts
from couch.teacher.client import Reply
from couch.teacher.guards import FAMILY, SOURCE, SUCCESS, TYPE
from couch.teacher.schema import enum_schema, valid
from couch.tests.test_teacher_loop import DOOR_JS, KEEP, build


@pytest.mark.parametrize("som", [False, True])
def test_full_live_contract_schema_requires_complete_new_goal_and_preserves_default(som):
    schema = enum_schema("LIVE", ["forward"], som=som, full_contract=True)
    reply = deepcopy(DOOR_JS)
    if som:
        reply["targets"] = [dict(label="door", cell="D3")]
        reply["hazards"] = []
    assert valid("LIVE", reply, schema)
    assert not valid("LIVE", reply | dict(contract=dict(action="keep")), schema)
    for key in ("action", "text", "type", "success", "timeout_s"):
        missing = deepcopy(reply)
        missing["contract"].pop(key)
        assert not valid("LIVE", missing, schema)
    missing = deepcopy(reply)
    missing["contract"]["success"].pop("completion_evidence")
    assert not valid("LIVE", missing, schema)
    default = enum_schema("LIVE", ["forward"], som=som)
    assert valid("LIVE", KEEP, default)


def test_full_contract_step_proposes_castle_navigation_over_active_frontier(tmp_path):
    source, loop = build(tmp_path)
    source.clock = lambda: 190.0
    loop.tc = deepcopy(loop.tc)
    loop.tc["live_full_contract"], loop.tc["live_current_only"] = True, True
    loop.client.mgr.att.append(
        instance=2,
        t_start=1800,
        t_end=-1,
        proposal_id=-1,
        schema_id=-1,
        source=SOURCE.index("frontier"),
        family=FAMILY.index("place"),
        type=TYPE.index("explore"),
        success=SUCCESS.index("node_reached"),
        text=b"Explore the remembered frontier",
        target_node=0,
    )
    requests = []
    reply = deepcopy(DOOR_JS)
    reply["narrative_delta"]["places_add"] = []

    def chat(messages, kind, schema):
        requests.append((messages, kind, schema))
        assert kind == "LIVE" and valid(kind, reply, schema) and not valid(kind, KEEP, schema)
        return Reply("raw", deepcopy(reply), True, "stop", 20, 10, 1, False)

    loop.client.chat, loop.triggers = chat, lambda: None
    loop.admission.queue.clear()
    loop.queued.clear()
    loop.push(dict(kind="LIVE", forced=True))
    loop.step()
    assert len(requests) == 1 and len(loop.tables["contracts"]) == 1
    proposal = loop.tables["contracts"].rows[0]
    assert proposal["type"] == TYPE.index("navigate") and proposal["success"] == SUCCESS.index("place_transition")
    assert proposal["text"] == DOOR_JS["contract"]["text"].encode() and proposal["tag_instance"] == 2
    text = " ".join(p.get("text", "") for p in requests[0][0][1]["content"])
    assert "Explore the remembered frontier" in text
    assert "Repeat the full active goal" in text and "manager decides" in text
    assert "contract: keep the active one, or new." not in text


def test_default_prompt_keeps_existing_contract_protocol():
    assert "contract: keep the active one, or new." in prompts.P["live"]
