"""The bridge: an offline reasoner's game knowledge, made dense.

GAME-AGNOSTIC. Nothing here names a game, an object, or an objective.
Every word of game content in a run comes out of the reasoner's own
mouth, in reply to templates that describe only "one video game".

WHY THIS SHAPE. The reasoner cannot be in the control loop (measured:
action-picking at chance) and cannot rank progress (measured: chance).
Two of its behaviours ARE reliable: it recognises the game from the
agent's own frames, and it BINDS a named thing to the frame that shows
it (~0.9 precision, findings.md). This session measured the third
directly: asked open-endedly "which of these shows the way onward", it
picked 6/4/4/1/8 on five draws of one deck -- chance over eight. So the
bridge is built out of naming and binding only:

  PLAN    show the agent's own frames -> the reasoner names, from its
          own priors, the concrete visible things to head for.
  GROUND  every named thing is bound against the agent's own frames by
          repeated yes/no votes. A hallucinated objective binds to
          nothing, so GROUNDING IS THE FILTER -- we never have to judge
          whether the reasoner was right, only whether the world
          contains what it named.
  ADMIT   absolute score + margin over the field + an inverse check +
          a relevance check, all by vote (temperature 1.0 is mandatory
          for this model, so a single call is noise and an ensemble is
          the unit of judgement).
  NOMINATE the winning frame's abstract state becomes a RUNG: a target
          in the adapter's own state space, which the existing
          potential-based shaping turns into dense reward at decision
          rate, for free, with the reasoner nowhere near the loop.

So "where the reasoner wants the agent to go" is represented as a
POTENTIAL over the adapter's abstract state, ordered by the reasoner
and grounded in states the agent itself stood in. It is deliberately
NOT an embedding: findings.md kills both halves of that -- this
reasoner's vision tower is not text-aligned, and raw feature distance
is pose-dominated and must never be a progress measure.

Rule 3 holds by construction: a rung's coordinates are always read off
a frame the agent itself produced. Nobody types a waypoint.

WHAT THIS MODULE IS AFTER 2026-08-12. The NOMINATE stage above -- the
one that turns the reasoner's words into a COORDINATE -- is REFUTED, and
the refutation is narrow and exact: a frame's telemetry position is
where the agent STOOD while LOOKING at a thing, so a correctly named,
correctly bound objective nominated four places the agent had already
been and was worth zero progress. PLAN, GROUND and ADMIT are untouched
by that; only the last step was wrong.

The policy is now GOAL-CONDITIONED and takes a PICTURE rather than a
coordinate, so the last step is REPLACED rather than repaired.
`rl.goalsetter` reuses this module's templates, its VoteClient ensemble
and its farthest-point decks, adds a localisation stage, and emits an
`rl.goals.Goal` -- an image the agent itself captured -- where this one
emitted a Rung. What stays here and stays load-bearing: the LADDER, the
per-scene Target the portal mechanism writes into, and the nominators,
which remain the honest control for TARGET selection and the measured
reason the goal setter exists at all.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from rl.experience import ExperienceDeck, ExperienceRow
from rl.reward import SceneCounts, Target

# ---------------------------------------------------------------------
# Templates. These name no game, no object, no goal. Read them as the
# whole of the human contribution to the agent's game knowledge.
# ---------------------------------------------------------------------

PLAN_TEMPLATE = (
    "The attached {n} images are places a player has actually stood in "
    "one video game. The player has been wandering this area without "
    "making progress. If you recognise the game, name it. Then, from "
    "your own knowledge of that game, list the concrete things the "
    "player should HEAD FOR to advance beyond this area -- an entrance, "
    "a structure, a landmark, something they can walk or climb to. Most "
    "immediate first. Every item must be a physical thing in the 3D "
    "world that would be visible on screen, never an interface element, "
    "never an abstract instruction. Reply as:\n"
    "GAME: <name or unknown>\n"
    "1. <thing to head for>\n2. <thing>\n3. <thing>\n4. <thing>"
)

BIND_TEMPLATE = (
    "Does this image clearly show {statement}? Answer with exactly YES "
    "or NO."
)

INVERSE_TEMPLATE = (
    "Look at this image. Is it TRUE that there is no {statement} "
    "anywhere in view? Answer with exactly YES or NO."
)

RELEVANCE_TEMPLATE = (
    "This image is a place a player has stood in one video game. From "
    "your own knowledge of this game: is walking to {statement}, shown "
    "here, a step toward advancing beyond this area? Answer with "
    "exactly YES or NO."
)

_YES = re.compile(r"\s*YES", re.IGNORECASE)
_NUMBERED = re.compile(r"^\s*(\d)[.)]\s*(.+)$")


def _says_yes(reply: str) -> bool:
    return bool(_YES.match(reply.strip()))


def digest(text: str) -> str:
    """A short stable tag for one statement.

    Public because it is the SALT PREFIX every repeated vote about that
    statement is keyed on, and the VLM cache hashes the salt: without a
    per-statement, per-vote salt, "majority of 3" is ONE sample served
    three times out of the cache -- a measured defect, since fixed.
    Anything that votes about statements derives its salts through here,
    so the scheme stays one scheme.
    """

    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:10]


def normalise(statement: str) -> str:
    """Collapse a proposed objective to a comparison key."""

    text = statement.strip().lower()
    text = re.sub(r"^(the|a|an)\s+", "", text)
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------------
# The ladder
# ---------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class Rung:
    """One nominated place to head for, inside one scene."""

    scene: tuple[int, ...]
    position: tuple[float, ...]
    label: str
    source: str
    evidence: dict = field(default_factory=dict)

    def as_target(self) -> Target:
        return Target(position=self.position, scene=self.scene,
                      source=self.source)

    def meta(self) -> dict:
        return {"scene": list(self.scene),
                "position": [float(v) for v in self.position],
                "label": self.label, "source": self.source,
                "evidence": self.evidence}


class Ladder:
    """Per-scene nominated targets, plus how often each scene was entered.

    Two jobs, both game-agnostic:
      * hand the reward engine a Target for whichever scene the agent is
        standing in (dense within-scene shaping), and
      * count scene entries, so the generic scene-discovery bonus decays
        with familiarity instead of paying an agent to oscillate through
        a doorway.
    """

    def __init__(self, scenes: SceneCounts | None = None) -> None:
        self.rungs: dict[tuple[int, ...], Rung] = {}
        # The scene entry counts the reward engine is already keeping --
        # one owner, so the bonus and the bookkeeping can never disagree.
        self.scenes = scenes if scenes is not None else SceneCounts()
        self.history: list[dict] = []

    @property
    def visits(self) -> dict[tuple, int]:
        return self.scenes.counts

    @property
    def order(self) -> list[tuple]:
        return self.scenes.order

    # -- rungs ----------------------------------------------------------
    def set_rung(self, rung: Rung) -> None:
        previous = self.rungs.get(rung.scene)
        self.rungs[rung.scene] = rung
        self.history.append({"ts": time.time(), "scene": list(rung.scene),
                             "label": rung.label, "source": rung.source,
                             "replaced": None if previous is None
                             else previous.source})

    def rung_for(self, scene: tuple[int, ...]) -> Rung | None:
        return self.rungs.get(tuple(scene))

    def target_for(self, scene: tuple[int, ...]) -> Target | None:
        rung = self.rung_for(scene)
        return None if rung is None else rung.as_target()

    # -- scene bookkeeping ------------------------------------------------
    def known_scene(self, scene: tuple[int, ...]) -> bool:
        return self.scenes.seen(scene)

    # -- persistence -------------------------------------------------------
    def meta(self) -> dict:
        return {
            "rungs": [rung.meta() for rung in self.rungs.values()],
            "visits": [{"scene": list(scene), "count": count}
                       for scene, count in self.visits.items()],
            "order": [list(scene) for scene in self.order],
            "history": self.history[-200:],
        }

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.meta(), indent=1), encoding="ascii")
        return path

    @classmethod
    def load(cls, path: Path, scenes: SceneCounts | None = None) -> "Ladder":
        ladder = cls(scenes)
        path = Path(path)
        if not path.exists():
            return ladder
        meta = json.loads(path.read_text(encoding="ascii"))
        for row in meta.get("rungs", []):
            ladder.rungs[tuple(row["scene"])] = Rung(
                scene=tuple(row["scene"]),
                position=tuple(float(v) for v in row["position"]),
                label=str(row["label"]), source=str(row["source"]),
                evidence=dict(row.get("evidence", {})))
        for scene in (tuple(s) for s in meta.get("order", [])):
            ladder.scenes.order.append(scene)
            ladder.scenes.counts.setdefault(scene, 0)
        for row in meta.get("visits", []):
            ladder.scenes.counts[tuple(row["scene"])] = int(row["count"])
        ladder.history = list(meta.get("history", []))
        return ladder


# ---------------------------------------------------------------------
# Nominators. Same signature, one varied component in the A/B.
# ---------------------------------------------------------------------

class FrontierNominator:
    """No reasoner: the deepest state the agent reached in this scene.

    This is the control arm, and it is also what the stack did before
    the bridge existed (rl.rings.frontier_target), lifted to the deck so
    both arms draw their targets from the same pool of experience.
    """

    name = "frontier"

    def nominate(self, deck: ExperienceDeck, scene: tuple[int, ...],
                 origin: tuple[float, ...] | None, seed: int = 0) \
            -> Rung | None:
        rows = deck.in_scene(scene).rows
        if not rows:
            return None
        if origin is None or len(origin) != len(rows[0].position):
            origin = rows[0].position
        best = max(rows, key=lambda r: math.dist(r.position, origin))
        return Rung(scene=tuple(scene), position=best.position,
                    label="furthest state reached in this scene",
                    source=f"frontier:{best.frame.name}",
                    evidence={"distance_from_origin":
                              round(math.dist(best.position, origin), 1),
                              "candidates": len(rows)})


class NullNominator:
    """Nominates nothing, ever. The honest "this run's targets are not
    nominated from frames" setting, and the control for any comparison
    whose variable lives outside the bridge."""

    name = "none"

    def nominate(self, deck: ExperienceDeck, scene: tuple[int, ...],
                 origin: tuple[float, ...] | None, seed: int = 0) \
            -> Rung | None:
        return None


class VoteClient:
    """Thin ensemble wrapper over a VLM chat client.

    Temperature 1.0 is mandatory for this model (greedy degenerates --
    findings.md), so a single call is a biased draw, not an answer. The
    unit of judgement here is always a vote fraction.
    """

    def __init__(self, vlm, max_tokens: int = 8) -> None:
        self.vlm = vlm
        self.max_tokens = int(max_tokens)
        self.calls = 0
        self.seconds = 0.0

    def ask(self, images, prompt: str, max_tokens: int, salt: str) -> str:
        started = time.perf_counter()
        reply = self.vlm._generate(list(images), prompt, max_tokens, salt=salt)
        self.seconds += time.perf_counter() - started
        self.calls += 1
        return reply

    def fraction(self, image, prompt: str, votes: int, salt: str) -> float:
        hits = 0
        for index in range(int(votes)):
            hits += int(_says_yes(
                self.ask([image], prompt, self.max_tokens, f"{salt}-{index}")))
        return hits / float(max(1, votes))


@dataclass
class NominatorSettings:
    plan_rounds: int = 6
    plan_deck: int = 8
    max_statements: int = 6
    probe_frames: int = 12
    probe_votes: int = 1
    shortlist: int = 3
    candidates: int = 32
    coarse_votes: int = 3
    finalists: int = 4
    fine_votes: int = 9
    admit_p: float = 0.6
    admit_margin: float = 0.2
    admit_inverse: float = 0.5
    admit_relevance: float = 0.5


class GemmaNominator:
    """PLAN -> GROUND -> ADMIT -> NOMINATE, entirely from generic templates.

    The reasoner is never asked to judge progress or choose an action.
    It is asked to NAME things and to say whether a named thing is in a
    picture, which are the two operations the record says it can do.
    """

    name = "gemma"

    def __init__(self, client: VoteClient,
                 settings: NominatorSettings | None = None,
                 log=None) -> None:
        self.client = client
        self.settings = settings or NominatorSettings()
        self.log = log or (lambda message: None)
        self.last_report: dict = {}

    # -- stage 1: the reasoner's own objectives ---------------------------
    def plan(self, deck: ExperienceDeck, seed: int) -> list[tuple[str, float]]:
        settings = self.settings
        pool = deck.spread(settings.plan_deck * settings.plan_rounds,
                           seed=seed)
        if not pool:
            return []
        weights: dict[str, float] = {}
        surface: dict[str, str] = {}
        games: list[str] = []
        for round_index in range(settings.plan_rounds):
            frames = [row.frame for row in
                      pool[round_index::settings.plan_rounds]][:settings.plan_deck]
            if not frames:
                continue
            reply = self.client.ask(
                frames, PLAN_TEMPLATE.format(n=len(frames)), 256,
                salt=f"plan-{seed}-{round_index}")
            for line in reply.splitlines():
                if line.strip().upper().startswith("GAME:"):
                    games.append(line.split(":", 1)[1].strip())
                    continue
                match = _NUMBERED.match(line)
                if not match:
                    continue
                text = match.group(2).strip().rstrip(".")
                if len(text) < 4 or len(text) > 120:
                    continue
                key = normalise(text)
                if not key:
                    continue
                # The reasoner's OWN ordering is its only ranking signal
                # we trust: earlier lines weigh more.
                weights[key] = weights.get(key, 0.0) + \
                    1.0 / float(match.group(1))
                surface.setdefault(key, text)
        self.last_report["games"] = games
        ranked = sorted(weights.items(), key=lambda kv: -kv[1])
        return [(surface[key], weight)
                for key, weight in ranked[:settings.max_statements]]

    # -- stage 2/3: grounding, then admission ------------------------------
    def nominate(self, deck: ExperienceDeck, scene: tuple[int, ...],
                 origin: tuple[float, ...] | None, seed: int = 0) \
            -> Rung | None:
        settings = self.settings
        scene = tuple(scene)
        in_scene = deck.in_scene(scene)
        if len(in_scene) < 4:
            self.log(f"bridge: only {len(in_scene)} frames in scene {scene}")
            return None
        started = time.perf_counter()
        self.last_report = {"scene": list(scene), "n_frames": len(in_scene)}

        statements = self.plan(in_scene, seed)
        self.last_report["statements"] = [
            {"text": text, "plan_weight": round(weight, 3)}
            for text, weight in statements]
        if not statements:
            self.log("bridge: the reasoner named nothing")
            return None
        self.log(f"bridge: {len(statements)} candidate objectives; "
                 f"game={self.last_report.get('games', [])[:1]}")

        # cheap probe: which named things exist in this world at all?
        probe_rows = in_scene.spread(settings.probe_frames, seed=seed + 1)
        probed = []
        for text, weight in statements:
            tag = digest(text)
            hits = sum(
                self.client.fraction(row.frame,
                                     BIND_TEMPLATE.format(statement=text),
                                     settings.probe_votes,
                                     f"probe-{seed}-{tag}-{i}")
                for i, row in enumerate(probe_rows))
            probed.append((hits / max(1, len(probe_rows)), weight, text))
            self.log(f"  probe '{text[:52]}' -> {probed[-1][0]:.2f}")
        # The probe ORDERS the shortlist; it never eliminates. A real
        # landmark can be visible in one frame out of twenty, so a cheap
        # sample missing it must not be able to veto it -- that failure
        # mode is silent and would look exactly like "the reasoner had
        # nothing useful to say".
        probed.sort(key=lambda row: (-min(row[0], 0.75), -row[1]))
        self.last_report["probe"] = [
            {"text": t, "probe": round(p, 3)} for p, _w, t in probed]
        shortlist = probed[:max(2, settings.shortlist)]

        candidates = in_scene.spread(settings.candidates, seed=seed + 2)
        best_statement, best_scores = None, None
        for _probe, _weight, text in shortlist:
            tag = digest(text)
            prompt = BIND_TEMPLATE.format(statement=text)
            scores = [(self.client.fraction(row.frame, prompt,
                                            settings.coarse_votes,
                                            f"coarse-{seed}-{tag}-{i}"), row)
                      for i, row in enumerate(candidates)]
            scores.sort(key=lambda row: -row[0])
            top = scores[0][0]
            mean = sum(s for s, _ in scores) / len(scores)
            separation = top - mean
            self.log(f"  ground '{text[:52]}' top={top:.2f} sep={separation:.2f}")
            if best_scores is None or (top, separation) > best_scores[0]:
                best_scores = ((top, separation), scores)
                best_statement = text
        if best_statement is None or best_scores is None:
            return None
        (top, separation), scores = best_scores
        self.last_report["ground"] = {
            "statement": best_statement, "top": round(top, 3),
            "separation": round(separation, 3),
            "coarse": [{"p": round(p, 3), "frame": r.frame.name}
                       for p, r in scores[:8]]}
        if top < settings.admit_p:
            self.log(f"bridge: nothing bound above {settings.admit_p} "
                     f"(best {top:.2f}); no rung")
            self.last_report["admitted"] = False
            self.last_report["reason"] = "no_binding"
            return None

        prompt = BIND_TEMPLATE.format(statement=best_statement)
        inverse = INVERSE_TEMPLATE.format(statement=best_statement)
        relevance = RELEVANCE_TEMPLATE.format(statement=best_statement)
        tag = digest(best_statement)
        finals = []
        for index, (_p, row) in enumerate(scores[:settings.finalists]):
            fine = self.client.fraction(row.frame, prompt, settings.fine_votes,
                                        f"fine-{seed}-{tag}-{index}")
            inv = 1.0 - self.client.fraction(row.frame, inverse,
                                             settings.fine_votes,
                                             f"inv-{seed}-{tag}-{index}")
            rel = self.client.fraction(row.frame, relevance,
                                       settings.fine_votes,
                                       f"rel-{seed}-{tag}-{index}")
            finals.append({"p": fine, "inverse_pass": inv, "relevance": rel,
                           "row": row})
            self.log(f"  admit {row.frame.name}: p={fine:.2f} "
                     f"inv={inv:.2f} rel={rel:.2f}")
        finals.sort(key=lambda row: -(row["p"] + row["inverse_pass"]
                                      + row["relevance"]))
        self.last_report["finalists"] = [
            {k: (round(v, 3) if isinstance(v, float) else v)
             for k, v in row.items() if k != "row"}
            | {"frame": row["row"].frame.name} for row in finals]

        winner = finals[0]
        runner_up = finals[1]["p"] if len(finals) > 1 else 0.0
        checks = {
            "p": winner["p"] >= settings.admit_p,
            "margin": (winner["p"] - runner_up) >= settings.admit_margin
            or len(finals) == 1,
            "inverse": winner["inverse_pass"] >= settings.admit_inverse,
            "relevance": winner["relevance"] >= settings.admit_relevance,
        }
        self.last_report["checks"] = checks
        self.last_report["wall_s"] = round(time.perf_counter() - started, 1)
        self.last_report["calls"] = self.client.calls
        if not (checks["p"] and checks["inverse"] and checks["relevance"]):
            self.log(f"bridge: '{best_statement[:52]}' failed admission "
                     f"{checks}; no rung")
            self.last_report["admitted"] = False
            self.last_report["reason"] = "admission"
            return None
        self.last_report["admitted"] = True

        row: ExperienceRow = winner["row"]
        source = (f"gemma:{tag}:{row.frame.name}"
                  f":p{winner['p']:.2f}:r{winner['relevance']:.2f}")
        return Rung(scene=scene, position=row.position, label=best_statement,
                    source=source,
                    evidence={"p": round(winner["p"], 3),
                              "inverse_pass": round(winner["inverse_pass"], 3),
                              "relevance": round(winner["relevance"], 3),
                              "margin": round(winner["p"] - runner_up, 3),
                              "frame": str(row.frame),
                              "tick": row.tick,
                              "calls": self.client.calls,
                              "wall_s": self.last_report["wall_s"]})


def load_nominator(name: str, log=None, settings: NominatorSettings | None
                   = None):
    """Resolve a nominator by name. The A/B's only switch."""

    if name == "none":
        # No nominator at all. Not an oversight: a run whose targets come
        # from somewhere else entirely (rl.portals) must be able to say
        # so, rather than leaving a second mechanism quietly writing
        # rungs over the one under test.
        return NullNominator()
    if name == "frontier":
        return FrontierNominator()
    if name == "gemma":
        from vlm import LlamaVLM

        return GemmaNominator(VoteClient(LlamaVLM(thinking=False)),
                              settings=settings, log=log)
    raise KeyError(f"no nominator named {name!r}")


class AsyncNominator:
    """Runs a nominator off the control loop. The reasoner never blocks.

    Hard constraint from the mission: the reasoner is async only. A
    nomination costs minutes of calls; practice keeps stepping while it
    runs and picks the rung up whenever it lands.
    """

    def __init__(self, nominator, log=None) -> None:
        self.nominator = nominator
        self.log = log or (lambda message: None)
        self._thread: threading.Thread | None = None
        self._result: Rung | None = None
        self._error: str | None = None
        self._lock = threading.Lock()
        self.requests = 0
        self.completions = 0
        self.failures = 0
        self.reports: list[dict] = []

    @property
    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def request(self, deck: ExperienceDeck, scene: tuple[int, ...],
                origin, seed: int) -> bool:
        if self.busy:
            return False
        self.requests += 1

        def work() -> None:
            try:
                rung = self.nominator.nominate(deck, scene, origin, seed)
                with self._lock:
                    self._result = rung
                    report = dict(getattr(self.nominator, "last_report", {}))
                    if report:
                        self.reports.append(report)
            except Exception as error:  # keep practice alive
                with self._lock:
                    self._error = f"{type(error).__name__}: {error}"

        self._thread = threading.Thread(target=work, daemon=True,
                                        name="nominator")
        self._thread.start()
        return True

    def collect(self) -> Rung | None:
        with self._lock:
            rung, self._result = self._result, None
            error, self._error = self._error, None
        if error is not None:
            self.failures += 1
            self.log(f"bridge: nomination failed: {error}")
        if rung is not None:
            self.completions += 1
        return rung


__all__ = [
    "AsyncNominator",
    "BIND_TEMPLATE",
    "FrontierNominator",
    "GemmaNominator",
    "INVERSE_TEMPLATE",
    "Ladder",
    "NominatorSettings",
    "PLAN_TEMPLATE",
    "RELEVANCE_TEMPLATE",
    "Rung",
    "VoteClient",
    "digest",
    "load_nominator",
    "normalise",
]
