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


def test_objective_first_outranks_new_scene(tmp_path):
    """A cell where a progress counter first increased is an objective: the
    archive reports it and the advice points a practice at it before further
    scenes; a skill targeting it silences the advice."""
    import torch
    from agent.archive import Archive
    from agent.coach import Coach, MockLLM
    from agent.mock_env import INSIDE, MockFleet

    fleet = MockFleet(2, seed=0)
    arch = Archive(tmp_path / "a", schema=fleet.spec.measure)
    coach = Coach(MockLLM(), fleet, arch, tmp_path, torch.device("cpu"), log=lambda s: None)
    coach.t0 = 0.0
    root = arch.add(fleet.save(0), fleet.boot_measure, parent=None, steps_from_parent=0, frame=fleet.current(0)[0])
    m_in = dict(fleet.boot_measure, level=INSIDE, x=600.0)
    inside = arch.add(fleet.save(0), m_in, parent=root.id if root else None, steps_from_parent=20, frame=fleet.current(0)[0])
    m_star = dict(m_in, x=900.0, stars=1)
    star = arch.add(fleet.save(0), m_star, parent=inside.id, steps_from_parent=40, frame=fleet.current(0)[0])
    assert star is not None
    pf = arch.progress_firsts()
    assert [(f, a, b, c.id) for f, a, b, c in pf] == [("stars", 0, 1, star.id)]
    adv = coach._advice()
    assert "OBJECTIVE" in adv and f"goal_cell={star.id}" in adv, adv
    assert "OBJECTIVE stars 0->1" in coach.t_archive_summary()[0]
    coach.skills["get_star"] = {"goal_cell": star.id, "status": "training"}
    assert "OBJECTIVE" not in coach._advice()
    coach.close()


def test_flat_rung_parks_the_skill(tmp_path):
    """A training skill whose current rung has been flat for 30 minutes (from
    its persisted curve, across runs) is parked as 'stalled' when the coach
    loads, and the advice stops asking to run it."""
    import json
    import torch
    from agent.archive import Archive
    from agent.coach import Coach, MockLLM
    from agent.mock_env import MockFleet
    from agent.practice import stalled_minutes

    pdir = tmp_path / "practice" / "flat"
    pdir.mkdir(parents=True)
    rates = {str(i): None for i in range(6)}
    rates.update({"4": 0.6, "3": 0.0})
    with open(pdir / "practice.jsonl", "w") as f:
        for run in range(2):                    # two runs of 20 minutes, t restarts per run
            for k in range(1, 41):
                f.write(json.dumps({"t": 30.0 * k, "decisions": k, "updates": k, "episodes": k, "cur_stage": 3,
                                    "stage_rates": rates, "ent": 3.0, "kl": 0.01}) + "\n")
    mins, stage, best = stalled_minutes(pdir)
    assert stage == 3 and 39 <= mins <= 41 and best == 0.0, (mins, stage, best)
    (tmp_path / "coach").mkdir()
    (tmp_path / "coach" / "skills.json").write_text(json.dumps({"flat": {"goal_cell": 1, "status": "training", "cur_stage": 3}}))
    fleet = MockFleet(2, seed=0)
    coach = Coach(MockLLM(), fleet, Archive(tmp_path / "a", schema=fleet.spec.measure), tmp_path, torch.device("cpu"),
                  log=lambda s: None)
    coach.t0 = 0.0
    assert coach.skills["flat"]["status"] == "stalled" and coach.skills["flat"]["stalled"]["stage"] == 3
    assert "run_practice it" not in coach._advice()
    # a rung that is being learned is not a stall
    with open(pdir / "practice.jsonl", "a") as f:
        f.write(json.dumps({"t": 1230.0, "decisions": 99, "updates": 99, "episodes": 99, "cur_stage": 3,
                            "stage_rates": dict(rates, **{"3": 0.5}), "ent": 3.0, "kl": 0.01}) + "\n")
    assert coach._check_stall("flat") == "" and coach.skills["flat"]["status"] == "training"
    coach.close()


def test_advice_alternates_practice_and_objective_hunting(tmp_path):
    """With a training skill and no objective in the archive, the advice after a
    run_practice asks for an exploration of the newest scene (prefer high);
    after any other tool it asks for the practice again."""
    import torch
    from agent.archive import Archive
    from agent.coach import Coach, MockLLM
    from agent.mock_env import INSIDE, MockFleet

    fleet = MockFleet(2, seed=0)
    arch = Archive(tmp_path / "a", schema=fleet.spec.measure)
    coach = Coach(MockLLM(), fleet, arch, tmp_path, torch.device("cpu"), log=lambda s: None)
    coach.t0 = 0.0
    root = arch.add(fleet.save(0), fleet.boot_measure, parent=None, steps_from_parent=0, frame=fleet.current(0)[0])         or next(iter(arch.by_id.values()))          # the coach already minted the boot cell
    inside = arch.add(fleet.save(0), dict(fleet.boot_measure, level=INSIDE, x=600.0), parent=root.id,
                      steps_from_parent=20, frame=fleet.current(0)[0])
    coach.skills["enter"] = {"goal_cell": inside.id, "status": "training", "cur_stage": 2, "stage_rates": {}}
    coach.last_tool = "run_practice"
    adv = coach._advice()
    assert "explore(" in adv and f"{{{INSIDE}: 5}}" in adv and "'high'" in adv, adv
    coach.last_tool = "explore"
    assert "run_practice" in coach._advice()
    coach.close()
