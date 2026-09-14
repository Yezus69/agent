import copy

import pytest

from couch.teacher import prompts
from couch.teacher.guards import apply
from couch.teacher.schema import enum_schema, valid
from couch.tests.test_guards import ctx, js


def reply(success, **contract):
    return dict(
        situation="The character is beside visible open ground.",
        progress="none",
        damage="none",
        contract=dict(
            action="new", text="Reach the open ground.", type="navigate", success=success, timeout_s=100, **contract
        ),
        targets=[],
        macro=[],
        hud_changed=False,
        narrative_delta=dict(places_add=[]),
    )


def test_navigation_waypoint_has_independent_visual_success_without_invented_door():
    success = dict(type="teacher_verify", completion_evidence="The character stands on the visible open ground.")
    proposal, reason = apply(js(type="navigate", text="Reach the open ground.", success=success), ctx())
    assert proposal is not None and proposal.success["type"] == 5, reason
    assert not proposal.targets and proposal.target_node == -1


@pytest.mark.parametrize("full", [False, True])
def test_current_only_schema_rejects_fabricated_map_references(full):
    schema = enum_schema("LIVE", ["stick_l", "A"], full_contract=full, node_ids=[])
    visual = reply(dict(type="teacher_verify", completion_evidence="The character stands on visible ground."))
    assert valid("LIVE", visual, schema)
    node = copy.deepcopy(visual)
    node["contract"]["success"] = dict(
        type="node_reached", node=1, completion_evidence="The character reaches the place."
    )
    assert not valid("LIVE", node, schema)
    for field in ("target_node", "preconditions"):
        fabricated = copy.deepcopy(visual)
        fabricated["contract"][field] = 1 if field == "target_node" else [dict(at_node=1)]
        assert not valid("LIVE", fabricated, schema)
    visual["narrative_delta"]["places_add"] = [dict(node=1, name="invented")]
    assert not valid("LIVE", visual, schema)


def test_shown_memory_node_can_be_reused_but_unshown_node_cannot():
    schema = enum_schema("LIVE", ["stick_l"], full_contract=True, node_ids=[4, 9])
    obj = reply(dict(type="node_reached", node=4, completion_evidence="The character reaches the remembered place."))
    assert valid("LIVE", obj, schema)
    obj["contract"]["success"]["node"] = 7
    assert not valid("LIVE", obj, schema)


def test_motor_current_frame_authority_does_not_inherit_legacy_menu_rule(monkeypatch):
    monkeypatch.setitem(prompts.BUILD, "LIVE", lambda _: [])
    system = prompts.messages("LIVE", dict(current_only=True, motor=True))[0]["content"]
    assert "Separate current visible facts from hypotheses" in system
    assert "Menus, dialogs, cutscenes: goal type" not in system
    assert "Historical experiment images establish past effects only" in prompts.P["motor_live"]
