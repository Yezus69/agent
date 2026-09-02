"""The coach loop end to end on the mock gym with a scripted LLM."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent.archive import Archive  # noqa: E402
from agent.coach import Coach, MockLLM, Notebook  # noqa: E402
from agent.llm import extract_tool_call  # noqa: E402
from agent.mock_env import MockFleet  # noqa: E402


def test_extract_tool_call():
    assert extract_tool_call('reasoning\n```json\n{"tool": "look", "args": {"n": 2}}\n```') == {"tool": "look", "args": {"n": 2}}
    assert extract_tool_call('no fence {"tool": "done", "args": {"reason": "x"}} trailing')["tool"] == "done"
    assert extract_tool_call("nothing here") is None
    # raw newlines inside a JSON string (models paste programs unescaped)
    raw = '```json\n{"tool": "define_practice", "args": {"name": "a", "goal_cell": 1, "program": "def reward(prev, cur, ctx):\n    return 1.0\n"}}\n```'
    assert "def reward" in extract_tool_call(raw)["args"]["program"]
    # program delivered in a separate python fence
    fenced = ('```python\ndef reward(prev, cur, ctx):\n    return 0.5\n```\n'
              '```json\n{"tool": "define_practice", "args": {"name": "b", "goal_cell": 1, "program": "python"}}\n```')
    assert extract_tool_call(fenced)["args"]["program"].startswith("def reward")


def test_notebook(tmp_path: Path):
    nb = Notebook(tmp_path / "nb.md")
    nb.write("Plan", "enter the castle")
    nb.log("hello")
    secs = nb.sections()
    assert secs["Plan"].strip() == "enter the castle"
    assert "hello" in secs["Log"]
    assert list(secs)[:6] == list(Notebook.SECTIONS)


def test_coach_loop_mock(tmp_path: Path):
    device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    fleet = MockFleet(8, seed=3)
    arch = Archive(tmp_path / "archive")
    llm = MockLLM(practice_minutes=1.5 if device.type == "cuda" else 0.5)
    coach = Coach(llm, fleet, arch, tmp_path, device, log=lambda s: None)
    coach.run(max_turns=14, max_minutes=8.0)
    tools = [json.loads(l)["call"]["tool"] for l in (tmp_path / "coach" / "transcript.jsonl").read_text().splitlines()]
    assert tools[0] == "look" and "explore" in tools and "define_practice" in tools and "run_practice" in tools
    assert tools[-1] == "done", tools
    skills = json.loads((tmp_path / "coach" / "skills.json").read_text())
    assert "enter_scene" in skills and skills["enter_scene"]["status"] in ("training", "complete")
    assert (tmp_path / "coach" / "body.pt").exists()
    nb = (tmp_path / "coach" / "notebook.md").read_text()
    assert "mock lesson" in nb and "turn 1: look" in nb
