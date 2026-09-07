"""The mind's three jobs against a scripted model: the notebook, judgements and their validation, the look."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent.mind import JUDGE_PROMPT, LOOK_PROMPT, PLAN_PROMPT, SYSTEM, Mind, Notebook, filmstrip  # noqa: E402


class ScriptedLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def chat(self, messages, images=None, **kw):
        self.prompts.append((messages[-1]["content"], len(images or [])))
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return reply if isinstance(reply, str) else json.dumps(reply)


def test_notebook_updates_persist_and_brief_what_the_look_needs(tmp_path):
    nb = Notebook(tmp_path / "notebook.json")
    assert nb.brief()["goal"].startswith("not yet formed")
    assert not nb.update({"controls": "A jumps"})                     # no goal, no step: not a plan
    assert nb.update({"goal": "collect stars", "plan": "enter the castle", "now": "the big door", "lessons": ["water is slow"],
                      "controls": "A jumps", "places": "a lawn"})
    again = Notebook(tmp_path / "notebook.json")
    assert again.data["plan"] == ["enter the castle"] and again.updated == 1
    assert set(again.brief()) == {"goal", "plan", "now", "lessons"}


def test_judge_validates_kind_valence_evidence_and_caches_interface_events(tmp_path):
    llm = ScriptedLLM([
        {"tool": "judge", "args": {"name": "star counter", "kind": "progress", "valence": 0.7, "respawn": "no", "evidence": "digit 0->1"}},
        {"tool": "judge", "args": {"name": "fell", "kind": "setback", "valence": 1.0, "respawn": True, "evidence": "back at the start"}},
        {"tool": "judge", "args": {"name": "guess", "kind": "progress", "valence": 1.0, "respawn": False, "evidence": ""}},
        {"tool": "judge", "args": {"name": "flicker", "kind": "progress", "valence": 1.0, "respawn": False, "evidence": "the icon",
                                   "before": "x 3 coins", "after": "x 3 coins"}},
    ])
    mind = Mind(llm, tmp_path, brief="a test game", log=lambda *a: None)
    before = [np.zeros((90, 160, 3), np.uint8)] * 3
    after = np.full((90, 160, 3), 90, np.uint8)
    first = mind.judge("hud:1:0:+", before, after, "walking", crop=np.zeros((8, 8, 3), np.uint8))
    assert first["kind"] == "progress" and first["valence"] == 0.5 and first["respawn"] is False
    assert len(llm.prompts) == 1 and llm.prompts[0][1] == 3 and "a test game" in llm.prompts[0][0]
    assert "BEFORE on the left" in llm.prompts[0][0]
    assert mind.judge("hud:1:0:+", before, after, "walking") == first and len(llm.prompts) == 1   # cached
    setback = mind.judge("cut:10:0", before, after, "")
    assert setback["kind"] == "setback" and setback["valence"] == -0.5 and setback["respawn"] is True
    guess = mind.judge("cut:11:0", before, after, "")
    assert guess["valence"] == 0.0                                    # a valence without evidence is withheld
    same = mind.judge("hud:2:0:+", before, after, "", crop=np.zeros((8, 8, 3), np.uint8))
    assert same["kind"] == "neutral" and same["reading"] == "x 3 coins -> x 3 coins"   # reads the same: no change
    saved = json.loads((tmp_path / "judgements.json").read_text())
    assert saved["judgements"]["hud:1:0:+"]["name"] == "star counter"
    assert Mind(llm, tmp_path, brief="a test game", log=lambda *a: None).judgements == mind.judgements
    saved["prompt"] = "stale"                                          # verdicts of another prompt are not reused
    (tmp_path / "judgements.json").write_text(json.dumps(saved))
    assert Mind(llm, tmp_path, brief="a test game", log=lambda *a: None).judgements == {}
    assert filmstrip(before, after).shape[1] == 4 * 324


def test_plan_rewrites_the_notebook_from_the_brief_and_evidence(tmp_path):
    llm = ScriptedLLM([{"tool": "plan", "args": {"goal": "get a star", "plan": ["cross the bridge", "open the door"],
                                                  "now": "the bridge", "lessons": [], "controls": "stick walks", "places": "grounds"}}])
    mind = Mind(llm, tmp_path, brief="Mario collects stars", log=lambda *a: None)
    nb = mind.plan(np.zeros((90, 160, 3), np.uint8), dict(outcomes=[{"outcome": "arrived"}], controls=[{"control": "A", "effect": 0.8}]),
                   reason="the life begins")
    assert nb["now"] == "the bridge" and mind.plans == 1
    prompt = llm.prompts[0][0]
    assert "Mario collects stars" in prompt and '"effect": 0.8' in prompt and "the life begins" in prompt
    assert mind.notebook.brief()["plan"] == ["cross the bridge", "open the door"]


def test_look_carries_the_notebook_and_reads_replan():
    args = dict(candidate=1, objective="a red door", goal="walk there", intent="walk", body_status="visible",
                body_state="ground", overlay="none", message="", replan=True)
    llm = SimpleNamespace(chat=lambda *a, **k: json.dumps(dict(tool="go", args=args)))
    mind = Mind(llm, None, brief="a test game", log=lambda *a: None)
    mind.notebook.update({"goal": "find the exit", "now": "the corridor"})
    mind.body_observer = SimpleNamespace(look=lambda frame: dict(avatar=[0.4, 0.5, 0.6, 0.9], avatar_point=[0.5, 0.9],
                                                                 body_status="corrected"))
    mind.target_observer = SimpleNamespace(look=lambda *a, **k: dict(box=None, point=None, visibility="absent", evidence={}))
    frame = np.random.default_rng(0).integers(0, 255, (180, 320, 3), dtype=np.uint8)
    chosen = mind.look(frame, {"actor": 0})
    assert chosen is not None and chosen["replan"] is True and chosen["point"] is not None
    assert chosen["objective"] == "a red door" and not chosen["no_body"]
    for text in (SYSTEM, LOOK_PROMPT, PLAN_PROMPT, JUDGE_PROMPT):
        assert "Mario" not in text and "castle" not in text            # the prompts know no game; the brief does
