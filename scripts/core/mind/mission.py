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
        # THE MILESTONE REGISTRY: token-sets of arrival names already
        # paid. Keyed by the NAME, not the step — plan text is unstable
        # across replans (a rephrased step must neither re-pay nor burn
        # a genuinely new milestone; adversarial review 2026-08-18
        # found both failure modes in the per-step counter).
        self.paid: list[list[str]] = []

    # -- construction -----------------------------------------------------
    def load_plan(self, plan_text: str) -> int:
        """Parse numbered lines into steps. Reloading a NEW plan carries
        each OLD step's knowledge to its single best-matching new step
        (most shared tokens; never duplicated across steps — the
        any-overlap merge doubled bindings on every resume, measured to
        128 copies in 8 cycles by the adversarial review)."""

        old = self.steps
        self.plan_text = str(plan_text)
        self.steps = []
        for line in self.plan_text.splitlines():
            m = _STEP_LINE.match(line)
            if not m:
                continue
            text = _DONE_MARK.sub("", m.group(2)).strip()
            self.steps.append({"index": int(m.group(1)), "text": text,
                               "tokens": sorted(_tokens(text)),
                               "bindings": [], "arrivals": 0})
        self.steps.sort(key=lambda s: s["index"])
        for previous in old:
            best, best_score = None, (0, 0)
            for step in self.steps:
                overlap = len(set(previous["tokens"]) & set(step["tokens"]))
                same = 1 if step["index"] == previous["index"] else 0
                if overlap > 0 and (overlap, same) > best_score:
                    best, best_score = step, (overlap, same)
            if best is not None:
                best["bindings"].extend(previous["bindings"])
                del best["bindings"][:-8]
                best["arrivals"] = max(best["arrivals"],
                                       int(previous["arrivals"]))
        if self.steps:
            self.reported_step = min(self.reported_step,
                                     self.steps[-1]["index"])
        return len(self.steps)

    # -- grounding (the agent's own lived confirmations) ------------------
    def ground(self, name: str, view, scene, bank_index: int,
               confirm: int = 1, radius: float = 1.2) -> dict | None:
        """Bind a named arrival to the best-matching step.

        -> {"step", "first_arrival", "confirmations"} or None. Match =
        token overlap between the arrival's name and a step's text.
        Bindings are (view, scene, bank ref at bind time, name); `view`
        is the arrival's pooled view vector (rl.view) and `radius` is a
        VIEW tolerance — L-79 retired the coordinate radius: "same
        place" is now judged on the screen, the only evidence the next
        game will also supply. A viewless arrival binds but can never
        corroborate.

        L-64 -- LANGUAGE MAY PROPOSE PROGRESS; IT CANNOT CERTIFY IT.
        `first_arrival` (the milestone the reward loop pays) needs the
        same name confirmed `confirm` times within `radius` of each
        other IN ONE SCENE. At HEAD 96fc95c a single utterance paid, and
        all six payments of run4 fired outdoors on a token match, 659
        seconds before the agent first entered the castle, while
        reported_step reached 9 ("Collect the Star") with 0 stars.
        Repetition at one place is the cheapest evidence that a name
        describes somewhere the agent actually keeps arriving. A view
        match under-counts across poses (L-2) and that errs SAFE: a
        milestone under-paid is a milestone, over-paid was the disease.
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
        here = ([round(float(v), 4) for v in view]
                if view is not None else None)
        best["bindings"].append({
            "name": str(name)[:60],
            "view": here,
            "scene": [int(v) for v in scene],
            "bank_index": int(bank_index),
        })
        del best["bindings"][:-8]          # newest 8 per step
        best["arrivals"] += 1
        # THE CORROBORATION (L-64): how many times this same name has
        # been confirmed at THIS place, in THIS scene. The binding just
        # appended counts as one.
        scene_key = [int(v) for v in scene]
        confirmations = 0
        for entry in best["bindings"]:
            if entry["scene"] != scene_key:
                continue
            if not (arrival_tokens & _tokens(entry["name"])):
                continue
            other = entry.get("view")
            if here is None or other is None:
                continue
            gap = sum((float(a) - float(b)) ** 2
                      for a, b in zip(other, here)) ** 0.5
            if gap <= float(radius):
                confirmations += 1
        # The milestone is once per NAMED PLACE ever (the paid registry
        # persists through checkpoints and replans): unfarmable, and a
        # rephrased plan can neither re-earn nor forfeit it.
        first = (confirmations >= max(1, int(confirm))
                 and all(not (arrival_tokens & set(entry))
                         for entry in self.paid))
        if first:
            self.paid.append(sorted(arrival_tokens))
        return {"step": int(best["index"]), "first_arrival": first,
                "confirmations": confirmations}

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

    def current_views(self) -> list:
        """The current step's bound VIEWS (newest first) — the
        concentration targets for leg starts (L-43), in the pixel state
        space (L-79)."""

        step = self.current_step()
        if step is None:
            return []
        return [binding["view"] for binding in reversed(step["bindings"])
                if binding.get("view") is not None]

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
                "scene_entries": self.scene_entries, "stars": self.stars,
                "paid": self.paid}

    def from_dict(self, state: dict) -> None:
        self.plan_text = str(state.get("plan_text", ""))
        self.steps = list(state.get("steps", []))
        for step in self.steps:
            step["tokens"] = list(step.get("tokens", []))
        self.reported_step = int(state.get("reported_step", 0))
        self.scene_entries = int(state.get("scene_entries", 0))
        self.stars = int(state.get("stars", 0))
        self.paid = [list(entry) for entry in state.get("paid", [])]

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
