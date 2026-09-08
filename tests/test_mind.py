"""The mind's judgements and their validation against a scripted model."""

from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent.mind import JUDGE_PROMPT, SEE_PROMPT, SYSTEM, Mind, filmstrip  # noqa: E402


class ScriptedLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def chat(self, messages, images=None, **kw):
        if "read_counter" in messages[-1]["content"]:          # the judge's independent reads of an interface crop
            self.counters = getattr(self, "counters", 0) + 1
            return json.dumps({"tool": "read_counter", "args": {"type": "counter", "digits": str((self.counters + 1) % 2)}})
        self.prompts.append((messages[-1]["content"], len(images or [])))
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return reply if isinstance(reply, str) else json.dumps(reply)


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
    assert mind.judge("hud:1:0:+", before, after, "walking", crop=np.zeros((8, 8, 3), np.uint8)) == first
    assert len(llm.prompts) == 1                                      # the same crop pixels: cached, no new call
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


def test_the_prompts_know_no_game():
    for text in (SYSTEM, SEE_PROMPT, JUDGE_PROMPT):
        assert "Mario" not in text and "castle" not in text            # the prompts know no game; the brief does
