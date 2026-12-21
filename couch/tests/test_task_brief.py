import pytest

from couch.brain.task_brief import parse_manual
from couch.configs import load


def test_actual_manual_has_goal_persistence_and_action_meanings():
    text = load("sm64")["brief"]
    brief = parse_manual(text)
    first = brief.objectives[0]
    assert len(first.heading) == 27
    assert first.heading == "OBJECTIVE OF THE WHOLE GAME"
    assert first.text == "collect Power Stars."
    assert "wins the game" in brief.objectives[-1].text
    assert any("every distinct star counts once" in c.text and "observation" in c.roles for c in brief.objectives)
    assert any("saving keeps" in c.text for c in brief.for_role("persistence"))
    assert any("at least that many" in c.text for c in brief.for_role("constraint"))
    assert any("A: jump" in c.text for c in brief.for_role("action"))
    assert any("loses a life" in c.text for c in brief.for_role("hazard"))
    assert any(c.heading.startswith("ITEMS AND OBJECTS") for c in brief.clauses)
    assert not any("HEALTH" in c.heading or "ENEMIES" in c.heading for c in brief.objectives)
    assert all(c.text == text[c.start : c.end] for c in brief.clauses)


def test_no_truncation_after_four_windows_or_long_headings():
    title = "The primary objective for " + "each " * 90 + "participant"
    values = " ".join(f"item{i}" for i in range(345))
    text = f"{title}：{values} final.\r\nUnknown Reference: Keep this, too."
    brief = parse_manual(text)
    assert brief.raw == text
    assert brief.objectives[0].heading == title
    assert brief.clauses[-1].text == "Keep this, too."
    chunks = brief.chunks()
    assert all(len(c.text.split()) <= 32 and text[c.start : c.end] == c.text for c in chunks)
    assert " ".join(c.text for c in chunks if "objective" in c.roles) == values + " final."
    with pytest.raises(ValueError):
        brief.chunks(0)


def test_kitchen_request_retains_distinct_constraints_and_hazards():
    text = (
        "## Family request\r\n"
        "Prepare breakfast for four.\r\n"
        "**Constraints:** Use only supplies already here.\n"
        "[Actions]\n"
        "- Lift: Pick up the lid.\n"
        "- Lower: Replace the lid.\n"
        "Hazards — Escaping steam may cause burns.\n"
        "Request: Prepare breakfast for four.\n"
        "## Unusual notes\n"
        "Café ☕\n"
    )
    brief = parse_manual(text)
    a, b = brief.objectives
    assert a.text == b.text == "Prepare breakfast for four."
    assert a.start < b.start
    assert len(brief.for_role("action")) == 2
    assert "Lift:" in brief.for_role("action")[0].text
    assert brief.for_role("hazard")[0].text == "Escaping steam may cause burns."
    assert brief.for_role("constraint")[0].text == "Use only supplies already here."
    assert brief.clauses[-1].text == "Café ☕"
    assert all(c.text == text[c.start : c.end] for c in brief.chunks(2))


def test_no_guessing_objective_and_no_loss_of_unstructured_or_empty_sections():
    assert not parse_manual("").clauses
    assert not parse_manual("Risk: Water may rise.").objectives
    text = "The goal is to retrieve the item.\n\n## Constraints\n## Safety\nKeep away."
    brief = parse_manual(text)
    assert brief.objectives[0].text == "The goal is to retrieve the item."
    assert brief.for_role("constraint")[0].text == "Constraints"
    assert brief.for_role("hazard")[0].text == "Keep away."
