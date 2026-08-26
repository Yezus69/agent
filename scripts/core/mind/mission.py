"""A persistent plan grounded in places the agent has actually reached.

Driver-authored steps become agent state; observations bind those steps to
visual places, while environment events provide hard progress evidence.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

#: Accept the numbering styles a driver model actually produces:
#: "1. x", "1) x", "1: x", "Step 1: x", "**1.** x", "- 1. x".
_STEP_LINE = re.compile(
    r"^\s*(?:[-*]\s*)?(?:\*\*)?(?:step\s+)?(\d+)[\.\):]\**\s*(.+?)\s*$",
    re.IGNORECASE)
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
        # Track awarded milestones by arrival name because step wording may
        # change across replans.
        self.paid: list[list[str]] = []

    # -- construction -----------------------------------------------------
    def load_plan(self, plan_text: str) -> int:
        """Parse numbered lines and transfer prior bindings by token overlap.

        Each old step maps to at most one new step so repeated reloads cannot
        duplicate its bindings.
        """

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
                               "bindings": [], "arrivals": 0,
                               "certified": False})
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
                best["certified"] = (bool(best.get("certified"))
                                     or bool(previous.get("certified")))
        if self.steps:
            self.reported_step = min(self.reported_step,
                                     self.steps[-1]["index"])
        return len(self.steps)

    # -- grounding --------------------------------------------------------
    def ground(self, name: str, view, scene, bank_index: int,
               confirm: int = 1, radius: float = 1.2) -> dict | None:
        """Bind a named arrival to the best-matching step.

        -> {"step", "first_arrival", "confirmations"} or None. Match =
        token overlap between the arrival's name and a step's text.
        Bindings are (view, scene, bank ref at bind time, name); `view`
        is the arrival's pooled view vector (rl.view) and `radius` is a
        view tolerance. Place identity comes from pixels rather than game
        coordinates. A viewless arrival binds but cannot corroborate another
        observation.

        Language proposes progress but does not certify it. `first_arrival`
        requires `confirm` observations with a matching name, scene, and view.
        This conservative test prevents a single report from creating a
        milestone reward.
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
        # Count matching observations at this visual place and scene.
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
        confirmed = confirmations >= max(1, int(confirm))
        if confirmed:
            # Three judge-verified arrivals at one consistent visual
            # place are evidence a scene crossing cannot provide INSIDE
            # a course: without this, the frontier can never advance
            # between the last portal and the objective, and the ladder
            # tops out at the entrance.
            best["certified"] = True
        # Award each named place once across checkpoints and replans. Names
        # must match exactly as token sets: one hallucinated 'king bob-omb'
        # must not consume the genuine 'bob-omb battlefield' milestone.
        # The caller marks payment via mark_paid AFTER actually paying,
        # so a bonus refused for a dead leg stays claimable.
        name_key = sorted(arrival_tokens)
        first = confirmed and all(name_key != list(entry)
                                  for entry in self.paid)
        return {"step": int(best["index"]), "first_arrival": first,
                "confirmations": confirmations}

    def mark_paid(self, name: str) -> None:
        """Record that `name`'s one-time milestone bonus was PAID."""

        name_key = sorted(_tokens(name))
        if name_key and all(name_key != list(entry)
                            for entry in self.paid):
            self.paid.append(name_key)

    def observe_step_report(self, step: int) -> None:
        """The driver's own STEP: n claim — advisory, monotone."""

        self.reported_step = max(self.reported_step, int(step))

    def observe_scene_entry(self, new_scene: bool = False,
                            launch_view=None, radius: float = 1.6) -> None:
        """Count a crossing; certify the current step only on evidence.

        Certification needs BOTH halves of the story: the crossing must
        discover a scene the campaign has never known (re-crossings and
        regressions prove nothing), and it must be LAUNCHED from a place
        already bound to the current step — otherwise the entered scene
        is somewhere else's discovery (observed: a wrong-door courtyard
        entry certifying 'enter the painting'). A step with no viewed
        bindings yet cannot be contradicted, so an unbound step still
        certifies on pure discovery.

        `launch_view` is one view or a deck of the last seconds of
        pre-crossing views: portals play transition animations, and the
        frame immediately before a crossing shows the animation, not the
        place the crossing was launched from (observed: the painting
        warp's zoom defeated single-frame attribution).
        """

        self.scene_entries += 1
        step = self.current_step()
        if step is None:
            return
        views = [b["view"] for b in step["bindings"]
                 if b.get("view") is not None]
        if views:
            # A BOUND step certifies on any crossing launched from its
            # own grounded place — the transit physically happened
            # there, novel destination or not. Requiring novelty had
            # deadlocked the frontier: the painting was crossed seven
            # times while its step stayed 'unproven' and the driver was
            # told to keep jumping into a painting it was already
            # through. Attribution, not novelty, is the safeguard.
            if launch_view is None:
                return
            launch = np.atleast_2d(np.asarray(launch_view,
                                              dtype=np.float32))
            bound = np.asarray(views, dtype=np.float32)
            gap = float(np.min(np.linalg.norm(
                bound[:, None, :] - launch[None, :, :], axis=2)))
            if gap > float(radius):
                return
        elif not new_scene:
            # An unbound step cannot be attributed: only pure discovery
            # certifies it.
            return
        step["certified"] = True

    def observe_star(self) -> None:
        """A collected star is the hardest evidence there is: it counts
        and certifies the step being worked when it happened."""

        self.stars += 1
        step = self.current_step()
        if step is not None:
            step["certified"] = True

    # -- current aim ------------------------------------------------------
    def frontier_step(self) -> dict | None:
        """The first step past the last evidence-certified one.

        Language proposes progress; only hard environment events certify
        it (attributed discoveries, confirmed arrivals, stars). The
        frontier is where practice belongs no matter what the driver
        claims — an uncertified claim of step 8 must not aim the whole
        curriculum at places the agent has never proven it reached.
        """

        if not self.steps:
            return None
        last = 0
        for step in self.steps:
            if step.get("certified"):
                last = max(last, int(step["index"]))
        for step in self.steps:
            if step["index"] > last:
                return step
        return self.steps[-1]

    def current_step(self) -> dict | None:
        """The step to aim at: the driver's reported position in its own
        plan, clamped to the evidence frontier; before any report, the
        first step with bindings, else the first step. Only the driver's
        claim is clamped — bindings are judged arrivals, real evidence."""

        if not self.steps:
            return None
        if self.reported_step > 0:
            frontier = self.frontier_step()
            for step in self.steps:
                if step["index"] >= self.reported_step:
                    return (step if step["index"] <= frontier["index"]
                            else frontier)
            return frontier
        for step in self.steps:
            if step["bindings"] and not step.get("certified"):
                return step
        return self.frontier_step() or self.steps[0]

    def current_views(self) -> list:
        """Return current-step view targets, newest first."""

        step = self.current_step()
        if step is None:
            return []
        return [binding["view"] for binding in reversed(step["bindings"])
                if binding.get("view") is not None]

    def aim_places(self) -> list:
        """(view, scene) aims for route planning, newest first.

        The DEEPEST step with viewed bindings, certified or not: a
        binding is a judge-verified arrival — hard evidence the place
        was reached — and practice aims at the deepest evidenced place
        even while the certification frontier lags behind (observed:
        the frontier waited on painting confirmations while verified
        in-course places already existed to climb toward)."""

        for step in reversed(self.steps):
            places = [(binding["view"], binding["scene"])
                      for binding in reversed(step["bindings"])
                      if binding.get("view") is not None]
            if places:
                return places
        return []

    def current_tokens(self) -> set:
        step = self.current_step()
        return set(step["tokens"]) if step is not None else set()

    def status_line(self) -> str:
        """One line for the driver's STATUS: where the mission stands.

        The named step is the evidence frontier: the earliest step the
        environment has not yet confirmed. Claimed progress beyond it is
        unproven, so that is where the work is."""

        step = self.current_step()
        if step is None:
            return ""
        return (f"ROUTE PLAN: the next step still needing completion is "
                f"step {step['index']} ('{step['text'][:60]}'). Work on "
                "it and include STEP: <number> in every reply.")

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
            step["certified"] = bool(step.get("certified", False))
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
                "certified": sum(1 for s in self.steps
                                 if s.get("certified")),
                "scene_entries": self.scene_entries, "stars": self.stars}


__all__ = ["Mission", "tokens"]
