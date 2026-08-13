"""CALIBRATION: pairs whose right answer is already known, planted in the
stream from the first hour.

Read this before touching anything below it.

WHY THIS IS NOT A STAGE. Every failure in this repo's record was a
mechanism that ran for hours while its own instrument said it was fine:
the prominence potential moved its own construct and not the objective;
the displacement ratchet was maximised by falling; portal-1 spent 93% of
a five-hour run with no target while `best_approach` read a flat line
because the instrument went blind with the thing it measured. So the
judge is not validated once and then trusted. A known-answer pair is
mixed into the labelling stream continuously, judged by EXACTLY the same
call the real pairs get, and its accuracy is printed in every progress
row beside the throughput.

WHERE THE PAIRS COME FROM, AND THE ONE DELIBERATE DEPARTURE. These are
mined from HARVESTED FORKS, not from natural near-forks in the logged
corpora. Two logged trajectories that pass within a few units of one
another are not a matched pair on this substrate: the camera state is not
in the telemetry, and findings.md's pose-domination law is precisely that
two frames of one spot with different cameras are not comparable (scored
0.26 and 0.00; within-place SD / across-place SD 0.445 on raw features).
A fork's siblings are restored from ONE savestate, so they share the
camera exactly, and the match is a property of the construction rather
than of a tolerance. Everything below therefore selects pairs out of
sibling sets by their measured CONSEQUENCES.

THE FAMILIES, pre-registered, strongest first.

  DEATH          one branch died inside the chunk, its sibling did not.
                 Game-native, objective-free, and cleanly separable --
                 this is the family THE KILL CONDITION IS WRITTEN
                 AGAINST. A reasoner that cannot tell dying from not
                 dying, over seconds of video, with thinking on and both
                 presentation orders averaged, is not carrying a signal
                 that any amount of distillation will recover.

                 MEASURED 2026-08-13, AND IT IS NEARLY EMPTY ON THIS
                 SUBSTRATE. 606 forks at horizon 40 gave 7 usable death
                 pairs; 449 forks at horizon 80 gave ZERO, and all seven
                 of its forks containing a death had ALL FOUR BRANCHES
                 DEAD. On this game, from these start states, dying
                 inside one to eight seconds is a property of the STATE
                 the fork was taken at, not of the chunk that followed
                 it -- an agent already falling dies whatever it presses,
                 and one that is not falling rarely dies in eight
                 seconds. So the family the kill condition rests on
                 CANNOT BE POWERED HERE, and `kill_check` returns
                 `insufficient_strong` rather than quietly promoting the
                 weaker directional families into its place.
  COUNTER        one branch moved the game's own progress counter.
                 Generic and empty on this corpus (3,078,010 logged rows
                 contain zero of them), which is exactly why it is here:
                 the day it is not empty it is the strongest family of
                 all, and no code has to change.
  APPROACH_VS_RETREAT   THE MOVEMENT-MATCHED NULL, which this repo makes
                 binding on any navigation claim. Both branches travelled
                 the same distance to within a tolerance; one ended
                 closer to an external reference and one further. Equal
                 motion, opposite direction.
  STAND_VS_APPROACH     THE AIM-VS-WALK CONTROL, and the one A_phi must
                 pass before it is allowed near the policy. One branch
                 barely moved; its sibling walked toward the reference.
                 This program's law is that a visual signal at range is
                 an ORIENTATION signal and an agent satisfies it by
                 AIMING rather than travelling -- it has now been
                 measured twice. A judge, or a distilled net, that
                 prefers the branch which stayed put has reproduced that
                 failure, and it is better to find out in an hour than in
                 five.

THE REFERENCE IS MINED, NEVER TYPED (v3 rule 3). The two directional
families need one external point to be closer to or further from, and it
comes out of `rl.portals`' record of where the game's own scene channel
has been observed to change. Nobody writes a coordinate. With no portal
memory those two families are SKIPPED and reported as skipped, rather
than quietly falling back to something typed.

GAME-AGNOSTIC. No game name, no objective, no waypoint.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

#: Families in the order they are trusted. `weak` families are reported
#: separately and are never allowed to carry the kill condition.
FAMILIES = ("death", "counter", "approach_vs_retreat", "stand_vs_approach")
STRONG_FAMILIES = ("death", "counter")


@dataclass(frozen=True, slots=True)
class CalibrationPair:
    """One sibling pair whose better branch is known from telemetry.

    `winner` is the branch index the ground truth says is better, and it
    is DERIVED FROM THE ADAPTER'S OWN CHANNELS -- never from a judgement,
    never from a reward, never from a human's opinion about the game.
    """

    fork: int
    i: int
    j: int
    winner: int
    family: str
    margin: float
    evidence: dict = field(default_factory=dict)

    @property
    def truth(self) -> float:
        """+1 when branch i is the better one, -1 when j is."""

        return 1.0 if int(self.winner) == int(self.i) else -1.0

    def meta(self) -> dict:
        return {"fork": int(self.fork), "i": int(self.i), "j": int(self.j),
                "winner": int(self.winner), "family": self.family,
                "margin": round(float(self.margin), 3),
                "evidence": self.evidence}


def _distance(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a, dtype=np.float64)
                                - np.asarray(b, dtype=np.float64)))


def load_reference(portals_path: Path | None) -> dict:
    """The external reference points, per scene, out of a mined memory.

    Returns {scene tuple: position}. A portal is a place the GAME'S OWN
    scene channel has been seen to change, mined by generic code from
    telemetry (`rl.portals`). This function reads that record and types
    nothing.
    """

    if portals_path is None:
        return {}
    path = Path(portals_path)
    if not path.exists():
        return {}
    blob = json.loads(path.read_text(encoding="ascii"))
    rows = blob.get("portals", blob if isinstance(blob, list) else [])
    reference: dict[tuple, list] = {}
    for row in rows:
        scene = tuple(int(v) for v in row.get("scene", ()))
        position = [float(v) for v in row.get("position", ())]
        if not scene or not position:
            continue
        # The most-observed portal out of a scene is the one the record
        # actually supports; ties keep the first, which is the miner's
        # own merge order.
        current = reference.get(scene)
        if current is None or int(row.get("observations", 0)) \
                > int(current[1]):
            reference[scene] = (position, int(row.get("observations", 0)))
    return {scene: value[0] for scene, value in reference.items()}


class CalibrationMiner:
    """Selects known-answer pairs out of harvested fork records."""

    def __init__(self, reference: dict | None = None,
                 match_tolerance: float = 0.15,
                 stand_threshold: float = 60.0,
                 approach_margin: float = 120.0) -> None:
        #: Two travelled distances count as MATCHED within this relative
        #: gap. 0.15 is deliberately tight: the whole force of a
        #: movement-matched null is that the two branches moved the same
        #: amount, so a loose tolerance turns the family into "one moved
        #: more", which is a different and much easier question.
        self.reference = dict(reference or {})
        self.match_tolerance = float(match_tolerance)
        #: Below this much travel, a branch did not go anywhere. In the
        #: adapter's own state-space units, and compared against the
        #: novelty cell size a run already uses rather than invented.
        self.stand_threshold = float(stand_threshold)
        #: A branch must beat its sibling's distance-to-reference by this
        #: much to count as "the one that approached". Otherwise the pair
        #: is a fair toss dressed as ground truth.
        self.approach_margin = float(approach_margin)
        self.skipped: dict[str, int] = {}

    def _skip(self, reason: str) -> None:
        self.skipped[reason] = self.skipped.get(reason, 0) + 1

    def mine(self, records: list[dict]) -> list[CalibrationPair]:
        pairs: list[CalibrationPair] = []
        for record in records:
            pairs.extend(self.mine_one(record))
        return pairs

    def mine_one(self, record: dict) -> list[CalibrationPair]:
        fork = int(record.get("index", -1))
        branches = record.get("branches") or []
        if fork < 0 or len(branches) < 2:
            return []
        scene = tuple(int(v) for v in record.get("fork_scene", ()))
        origin = record.get("fork_position") or []
        target = self.reference.get(scene)
        out: list[CalibrationPair] = []

        # -- death: the strongest family, and the cheapest -------------
        died = [k for k, b in enumerate(branches) if not b.get("alive", True)]
        lived = [k for k, b in enumerate(branches) if b.get("alive", True)]
        for k in died:
            for m in lived:
                out.append(CalibrationPair(
                    fork, k, m, winner=m, family="death", margin=1.0,
                    evidence={"died": k, "survived": m}))

        # -- counter: empty here, generic, and correct the day it is not
        for k, branch in enumerate(branches):
            if int(branch.get("counter_delta", 0)) <= 0:
                continue
            for m, other in enumerate(branches):
                if m == k or int(other.get("counter_delta", 0)) > 0:
                    continue
                out.append(CalibrationPair(
                    fork, k, m, winner=k, family="counter",
                    margin=float(branch.get("counter_delta", 0)),
                    evidence={"counter_delta": branch.get("counter_delta")}))

        if target is None or not origin:
            self._skip("no_reference")
            return out

        # Distance to the reference, per branch, and how far each moved.
        gaps, travel = [], []
        for branch in branches:
            end = branch.get("end_position") or []
            same_scene = tuple(int(v) for v in branch.get("end_scene", ())) \
                == scene
            gaps.append(_distance(end, target) if (end and same_scene)
                        else float("nan"))
            travel.append(float(branch.get("displacement", 0.0)))
        start_gap = _distance(origin, target)

        for k in range(len(branches)):
            for m in range(k + 1, len(branches)):
                if not (math.isfinite(gaps[k]) and math.isfinite(gaps[m])):
                    continue
                closer, further = (k, m) if gaps[k] < gaps[m] else (m, k)
                separation = abs(gaps[k] - gaps[m])
                if separation < self.approach_margin:
                    continue
                # MOVEMENT-MATCHED: equal travel, opposite direction. The
                # bar this repo makes binding on any navigation claim.
                scale = max(travel[k], travel[m], 1e-6)
                matched = abs(travel[k] - travel[m]) / scale \
                    <= self.match_tolerance
                if matched and min(travel[k], travel[m]) > self.stand_threshold:
                    out.append(CalibrationPair(
                        fork, k, m, winner=closer,
                        family="approach_vs_retreat", margin=separation,
                        evidence={"gap_i": round(gaps[k], 1),
                                  "gap_j": round(gaps[m], 1),
                                  "start_gap": round(start_gap, 1),
                                  "travel_i": round(travel[k], 1),
                                  "travel_j": round(travel[m], 1)}))
                    continue
                # AIM-VS-WALK: one stayed put, the other walked toward it.
                stood = [x for x in (k, m) if travel[x] <= self.stand_threshold]
                if len(stood) == 1 and closer != stood[0] \
                        and travel[closer] > self.stand_threshold * 3:
                    out.append(CalibrationPair(
                        fork, k, m, winner=closer,
                        family="stand_vs_approach", margin=separation,
                        evidence={"gap_i": round(gaps[k], 1),
                                  "gap_j": round(gaps[m], 1),
                                  "start_gap": round(start_gap, 1),
                                  "stood": stood[0],
                                  "travel_i": round(travel[k], 1),
                                  "travel_j": round(travel[m], 1)}))
        return out


# ---------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------

def score(rows: list[dict], tie_floor: float = 0.1) -> dict:
    """Judge accuracy on calibration pairs, by family and by horizon.

    A row is {family, truth, m, horizon, usable}. Only USABLE and
    DECISIVE rows count: a pair the symmetrisation refused as position
    bias is not evidence about accuracy, and neither is one the judge
    called a tie. Both are reported so a judge that is right whenever it
    commits but almost never commits cannot hide behind a good accuracy.
    """

    report: dict = {"n_total": len(rows)}
    by_family: dict[str, list] = {}
    by_horizon: dict[str, list] = {}
    for row in rows:
        if not row.get("usable"):
            continue
        m = float(row.get("m", 0.0))
        if abs(m) <= float(tie_floor):
            continue
        truth = float(row.get("truth", 0.0))
        if truth == 0.0:
            continue
        correct = float(np.sign(m) == np.sign(truth))
        by_family.setdefault(str(row.get("family", "?")), []).append(correct)
        by_horizon.setdefault(str(row.get("horizon", "?")), []).append(correct)

    def summarise(values: list) -> dict:
        n = len(values)
        if not n:
            return {"n": 0}
        p = float(np.mean(values))
        se = math.sqrt(max(p * (1.0 - p), 1e-9) / n)
        return {"n": n, "accuracy": round(p, 4),
                "ci_low": round(p - 1.96 * se, 4),
                "ci_high": round(p + 1.96 * se, 4),
                # Two-sided exact-ish p against an even chance, via the
                # normal approximation; n is small by construction here.
                "beats_chance": bool(p - 1.96 * se > 0.5)}

    report["by_family"] = {k: summarise(v) for k, v in sorted(by_family.items())}
    report["by_horizon"] = {k: summarise(v)
                            for k, v in sorted(by_horizon.items())}
    everything = [x for v in by_family.values() for x in v]
    report["overall"] = summarise(everything)
    strong = [x for k, v in by_family.items() if k in STRONG_FAMILIES
              for x in v]
    report["strong"] = summarise(strong)
    report["refused"] = {
        "unusable": sum(1 for r in rows if not r.get("usable")),
        "tie": sum(1 for r in rows if r.get("usable")
                   and abs(float(r.get("m", 0.0))) <= float(tie_floor)),
    }
    return report


#: THE PRE-WRITTEN KILL CONDITION, in one sentence, as a function.
KILL_SENTENCE = (
    "If symmetrized thinking-mode judgements cannot beat chance on cleanly "
    "separable calibration pairs at any horizon, the bridge premise is "
    "false: write the numbers to findings.md and stop steering. The "
    "fork/label infrastructure still stands as the session's deliverable.")


def kill_check(report: dict, min_n: int = 20) -> dict:
    """Has the premise failed? Answerable, and answerable by a machine.

    Cleanly separable means the STRONG families (death, counter). Beating
    chance means the 95% CI's lower bound is above 0.5 at SOME horizon --
    "at any horizon" in the sentence above is a disjunction, so a judge
    that works at four seconds and not at one is not killed, it is
    horizon-tuned.

    THE THIRD STATE IS THE ONE THIS CORPUS ACTUALLY LANDS IN, and it must
    not be reported as either of the other two. Death pairs need a branch
    that died where a sibling lived, and at four seconds per chunk they
    are rare: 606 harvested forks yielded SEVEN. So the strong families
    are under-powered here, and the evidence that exists is directional
    -- movement-matched and aim-vs-walk -- whose ground truth is only as
    good as the assumption that the mined reference is on the route. That
    is a weaker claim than the kill sentence was written against, and it
    is reported as `insufficient_strong` WITH the directional numbers
    beside it rather than as a pass, a fail, or a silence.
    """

    strong = report.get("strong", {})
    horizons = report.get("by_horizon", {})
    families = report.get("by_family", {})
    passing = [h for h, row in horizons.items()
               if row.get("n", 0) >= min_n and row.get("beats_chance")]
    directional = {k: v for k, v in families.items()
                   if k not in STRONG_FAMILIES}
    directional_passing = [k for k, v in directional.items()
                           if v.get("n", 0) >= min_n and v.get("beats_chance")]
    common = {"strong": strong, "directional": directional,
              "horizons_beating_chance": passing,
              "directional_beating_chance": directional_passing,
              "sentence": KILL_SENTENCE}
    if int(strong.get("n", 0)) < int(min_n):
        return {"verdict": "insufficient_strong",
                "n_strong": int(strong.get("n", 0)), "min_n": int(min_n),
                "note": (
                    "the cleanly separable families are under-powered; the "
                    "directional families below rest on the mined reference "
                    "being on the route and are weaker evidence"),
                **common}
    verdict = "alive" if (strong.get("beats_chance") or passing) else "killed"
    return {"verdict": verdict, **common}


__all__ = [
    "CalibrationMiner",
    "CalibrationPair",
    "FAMILIES",
    "KILL_SENTENCE",
    "STRONG_FAMILIES",
    "kill_check",
    "load_reference",
    "score",
]
