"""THE MISSION AS AGENT STATE: Gemma's plan becomes a grounded structure.

The owner's directive (2026-08-18 evening): fusing the reasoner and the
learner is not motor mimicry — the reasoner's PLAN must become something
the agent OWNS: parsed steps, each accumulating bindings to real places
as the agent's own grounded arrivals confirm them, a current step that
survives legs and checkpoints, and a director that AIMS at it (leg
starts concentrated near the step's places — L-43: concentration beats
coverage at a known wall — and goals preferred from its bindings).

Nothing here is hand-typed game knowledge (L-39): the steps come from
the driver model's own self-briefing, the bindings come from arrivals
the agent actually lived, and step progress comes from the driver's own
STEP reports — advisory structure, always vetoed by the environment
(a step is never 'done' by words alone; scene entries and stars are the
only hard confirmations, and they are recorded beside the claims).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

_STEP_LINE = re.compile(r"^\s*(\d+)[\.\)]\s*(.+?)\s*$")
_DONE_MARK = re.compile(r"\[DONE\]", re.IGNORECASE)
_STOPWORDS = frozenset(
    "the a an to of and or in on at into through this that with for is "
    "are it its go walk run head toward towards enter exit reach find "
    "locate use press hold your you mario then now first next".split())


def tokens(text: str) -> set:
    """Content tokens of a name or step line (shared with the director)."""

    return {token for token in re.findall(r"[a-z]+", text.lower())
            if token not in _STOPWORDS and len(token) > 2}


_tokens = tokens


class Mission:
    """The plan, parsed, grounded, and persistent."""

    def __init__(self) -> None:
        self.steps: list[dict] = []
        self.plan_text = ""
        self.reported_step = 0        # driver's own claim (advisory)
        self.scene_entries = 0        # environment's hard confirmations
        self.stars = 0

    # -- construction -----------------------------------------------------
    def load_plan(self, plan_text: str) -> int:
        """Parse numbered lines into steps. Reloading a NEW plan keeps
        old bindings where step tokens still match (knowledge survives
        replanning)."""

        old = self.steps
        self.plan_text = str(plan_text)
        self.steps = []
        for line in self.plan_text.splitlines():
            m = _STEP_LINE.match(line)
            if not m:
                continue
            text = _DONE_MARK.sub("", m.group(2)).strip()
            step = {"index": int(m.group(1)), "text": text,
                    "tokens": sorted(_tokens(text)), "bindings": [],
                    "arrivals": 0}
            for previous in old:
                if set(previous["tokens"]) & set(step["tokens"]):
                    step["bindings"].extend(previous["bindings"])
                    step["arrivals"] += previous["arrivals"]
            self.steps.append(step)
        self.steps.sort(key=lambda s: s["index"])
        return len(self.steps)

    # -- grounding (the agent's own lived confirmations) ------------------
    def ground(self, name: str, position, scene, bank_index: int) -> int | None:
        """Bind a named arrival to the best-matching step; -> step index.

        Match = token overlap between the arrival's name and a step's
        text. Bindings are (position, scene, bank goal index at bind
        time, name); the director re-resolves bank indices by identity.
        """

        arrival_tokens = _tokens(name)
        if not arrival_tokens:
            return None
        best, best_overlap = None, 0
        for step in self.steps:
            overlap = len(arrival_tokens & set(step["tokens"]))
            if overlap > best_overlap:
                best, best_overlap = step, overlap
        if best is None:
            return None
        best["bindings"].append({
            "name": str(name)[:60],
            "position": [float(v) for v in position],
            "scene": [int(v) for v in scene],
            "bank_index": int(bank_index),
        })
        del best["bindings"][:-8]          # newest 8 per step
        best["arrivals"] += 1
        return int(best["index"])

    def observe_step_report(self, step: int) -> None:
        """The driver's own STEP: n claim — advisory, monotone."""

        self.reported_step = max(self.reported_step, int(step))

    def observe_scene_entry(self) -> None:
        self.scene_entries += 1

    def observe_star(self) -> None:
        self.stars += 1

    # -- the aim ----------------------------------------------------------
    def current_step(self) -> dict | None:
        """The step to aim at: the driver's reported position in its own
        plan, clamped to steps that exist; before any report, the first
        step with bindings, else the first step."""

        if not self.steps:
            return None
        if self.reported_step > 0:
            for step in self.steps:
                if step["index"] >= self.reported_step:
                    return step
            return self.steps[-1]
        for step in self.steps:
            if step["bindings"]:
                return step
        return self.steps[0]

    def current_positions(self) -> list:
        """The current step's bound positions (newest first) — the
        concentration targets for leg starts (L-43)."""

        step = self.current_step()
        if step is None:
            return []
        return [binding["position"] for binding in
                reversed(step["bindings"])]

    def current_tokens(self) -> set:
        step = self.current_step()
        return set(step["tokens"]) if step is not None else set()

    def status_line(self) -> str:
        """One line for the driver's STATUS: where the mission stands."""

        step = self.current_step()
        if step is None:
            return ""
        return (f"ROUTE PLAN: you are on step {step['index']} "
                f"('{step['text'][:60]}'). Include STEP: <number> in "
                "every reply.")

    # -- persistence -------------------------------------------------------
    def to_dict(self) -> dict:
        return {"plan_text": self.plan_text, "steps": self.steps,
                "reported_step": self.reported_step,
                "scene_entries": self.scene_entries, "stars": self.stars}

    def from_dict(self, state: dict) -> None:
        self.plan_text = str(state.get("plan_text", ""))
        self.steps = list(state.get("steps", []))
        for step in self.steps:
            step["tokens"] = list(step.get("tokens", []))
        self.reported_step = int(state.get("reported_step", 0))
        self.scene_entries = int(state.get("scene_entries", 0))
        self.stars = int(state.get("stars", 0))

    def save(self, path: Path) -> None:
        path = Path(path)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=1, sort_keys=True),
                       encoding="ascii")
        tmp.replace(path)

    def load(self, path: Path) -> bool:
        path = Path(path)
        if not path.exists():
            return False
        self.from_dict(json.loads(path.read_text(encoding="ascii")))
        return True

    def report(self) -> dict:
        step = self.current_step()
        return {"steps": len(self.steps),
                "current": step["index"] if step else 0,
                "reported": self.reported_step,
                "bound": sum(1 for s in self.steps if s["bindings"]),
                "scene_entries": self.scene_entries, "stars": self.stars}


__all__ = ["Mission", "tokens"]
