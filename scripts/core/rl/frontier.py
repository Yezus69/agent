"""THE FRONTIER: where a goal AHEAD of experience can legally come from.

READ THIS BEFORE TOUCHING ANYTHING BELOW IT.

THE MEASURED PROBLEM. Every goal the goal-conditioned stack has ever been
given was a place the agent had already stood -- that is what a goal
minted from experience, or bound to one of the agent's own frames, IS.
The 2026-08-12 A/B measured the consequence exactly: 46 goal arrivals
between two arms, 0 scene advances, and the REASONER ARM EXPLORED 29%
LESS than the control (novelty cells 917 -> 651, median radius 327 ->
201). That coverage collapse replicated the 2026-08-11 prominence A/B's
signature (cells -54%, radius -48%). Twice, a run given the reasoner's
construct narrowed its own coverage.

WHY IT COLLAPSED, MECHANICALLY. Both selectors could pick ANY row of the
deck, and the deck is dominated by where the agent spends its time --
which is the middle of the region it already covers. A chooser drawing
from the whole deck can, and did, select BACKWARD. Nothing structural
prevented it, and the prior A/B varied the candidate set and the chooser
at the same time, so it could not tell the two apart.

THE FIX, AND IT IS STRUCTURAL. Candidates come only from the EDGE of
experience, ordered outward and capped: what a chooser sees is the K
DEEPEST boundary states, so it CANNOT SELECT BACKWARD -- there is no
interior state in the set to select. Both arms of the A/B
draw from the IDENTICAL candidate list and differ only in which of those
candidates they pick, so the comparison isolates the chooser and nothing
else. If the coverage-shrink signature appears again it cannot be
"the reasoner sent it home", because home is not on the menu.

WHAT "EDGE" MEANS WITHOUT GAME KNOWLEDGE. Three generic quantities over
the adapter's declared position channels, in the same cells the reward's
count-based novelty already uses:

  EXPOSURE  how many of a cell's 2C axis-neighbours have NEVER been
            occupied. A secondary filter that removes enclosed pockets.
            CORRECTED 2026-08-12 AFTER MEASUREMENT: an absolute floor of
            1 is INERT in 3D, because an agent walks on surfaces and the
            cells above and below it are almost never occupied -- mean
            exposure on the first long arm was 4.5-5.5 out of 6, so every
            cell passed. The floor is now RELATIVE to the scene's own
            exposure distribution, and `exposure_threshold` is reported
            so an inert filter can never hide again.
  DEPTH     how far the cell is from the anchor the episodes START at,
            in the learned reachability metric's units (EXPECTED
            DECISIONS) when one is trained, Euclidean otherwise. THIS IS
            THE RANKING, AND WITH THE TOP-K CAP IT IS WHAT CARRIES THE
            "cannot select backward" GUARANTEE: what a chooser is offered
            is the K DEEPEST cells, so an interior state is off the menu
            because it is not deep, not because a neighbour count
            excluded it. Do not attribute the guarantee to exposure.
  RARITY    the cell's visit count. The tie-break.

THE FRONTIER MOVES BY ITSELF. Cells fill in as the agent covers them,
their neighbours stop being empty, and they drop out of the set. Nothing
schedules this and nothing has to be re-tuned: a goal supply defined as
"the boundary of what has been seen" is expansion-complete by
construction. That is also the only cold-start-legal source of a distant
goal -- goals get further out exactly as fast as the agent does -- and
it is why this module needs no corpus, no replay and no reasoner to
work. It returns an empty list on an empty deck and the run is
goal-free, which is a valid run (rl.goals manufactures goals from the
agent's own windows regardless).

WHAT THIS IS NOT. It is not a reward, it is not shown to the policy, and
it makes no claim about which frontier cell is worth reaching. It
answers one question -- which of the agent's own states are on the edge
of what it has seen, ordered outward -- and hands the answer to whoever
chooses.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from rl.experience import ExperienceDeck, ExperienceRow


@dataclass(frozen=True, slots=True)
class FrontierCandidate:
    """One edge-of-experience state, with the numbers that put it there."""

    row: ExperienceRow
    cell: tuple
    exposure: int            # empty axis-neighbours, 0..2C
    exposure_threshold: float  # what the filter actually demanded
    visits: int              # rows the deck holds in this cell
    depth: float             # distance from the anchor, in the active units
    depth_units: str         # "decisions" (learned metric) | "state"

    def meta(self) -> dict:
        return {"tick": int(self.row.tick), "exposure": int(self.exposure),
                "exposure_threshold": float(self.exposure_threshold),
                "visits": int(self.visits), "depth": round(float(self.depth), 2),
                "depth_units": self.depth_units,
                "position": [float(v) for v in self.row.position],
                "scene": [int(v) for v in self.row.scene]}


def cell_of(position, cell: float) -> tuple:
    return tuple(int(math.floor(float(v) / cell)) for v in position)


def _neighbours(key: tuple) -> list[tuple]:
    out: list[tuple] = []
    for axis in range(len(key)):
        for delta in (-1, 1):
            moved = list(key)
            moved[axis] += delta
            out.append(tuple(moved))
    return out


class FrontierIndex:
    """Cell occupancy for one scene's rows, and the three edge quantities.

    Pure and testable: it takes rows and numbers, never a network, never
    an emulator, and never a game.
    """

    __slots__ = ("cell", "occupied", "rows_by_cell")

    def __init__(self, rows: list[ExperienceRow], cell: float) -> None:
        if not (cell > 0):
            raise ValueError("frontier cell size must be positive")
        self.cell = float(cell)
        self.rows_by_cell: dict[tuple, list[ExperienceRow]] = {}
        for row in rows:
            key = cell_of(row.position, self.cell)
            self.rows_by_cell.setdefault(key, []).append(row)
        self.occupied = set(self.rows_by_cell)

    def __len__(self) -> int:
        return len(self.occupied)

    def exposure(self, key: tuple) -> int:
        """Axis-neighbours of `key` that nothing has ever occupied."""

        return sum(1 for n in _neighbours(key) if n not in self.occupied)

    def interior_fraction(self, threshold: int) -> float:
        if not self.occupied:
            return 0.0
        interior = sum(1 for key in self.occupied
                       if self.exposure(key) < threshold)
        return interior / len(self.occupied)


def frontier_candidates(
    deck: ExperienceDeck,
    scene: tuple | None,
    *,
    cell: float = 200.0,
    count: int = 24,
    anchor: tuple[float, ...] | None = None,
    metric=None,
    min_exposure: int = 1,
    exposure_percentile: float = 60.0,
    seed: int = 0,
) -> list[FrontierCandidate]:
    """The `count` deepest boundary states of one scene, ordered outward.

    `anchor` is where episodes START -- the reference the depth ranking
    is measured from. Passing None falls back to the CENTROID of the
    deck's own rows, which is the honest anchor-free reading of "far
    from the bulk of experience" and needs no caller knowledge.

    `metric` is an `rl.reach.ReachMetric` or None. When it is trained the
    depth is in EXPECTED DECISIONS, which is the only measure in this
    stack that knows a moat is far from the door above it; without one it
    is Euclidean in the adapter's state space, which is the previous
    state of the art and not a hole.
    """

    if scene is not None:
        deck = deck.in_scene(tuple(scene))
    rows = deck.rows
    if not rows or count <= 0:
        return []
    index = FrontierIndex(rows, cell)

    # THE EXPOSURE FILTER, and an honest account of how much it does.
    # An ABSOLUTE floor of 1 empty neighbour is INERT on real 3D data:
    # measured on the first long arm, mean exposure was 4.5-5.5 of 6,
    # because the agent walks on surfaces and the cells above and below
    # it are almost never occupied. Every cell passed. So the floor is
    # RELATIVE as well: keep cells at or above a percentile of the
    # scene's OWN exposure distribution, which self-calibrates to
    # whatever dimensionality and geometry the adapter declares.
    #
    # State plainly what carries the "cannot select backward" guarantee:
    # it is the DEPTH RANKING AND THE TOP-K CAP below. The `count`
    # candidates returned are the count DEEPEST boundary cells, so an
    # interior state is not on the menu because it is not deep, not
    # because a neighbour count excluded it. Exposure is a secondary
    # filter that removes enclosed pockets; it is not the guarantee.
    exposures = {k: index.exposure(k) for k in index.occupied}
    relative = float(np.percentile(
        np.asarray(list(exposures.values()), dtype=np.float64),
        float(exposure_percentile))) if exposures else 0.0
    threshold = max(float(min_exposure), relative)
    keys: list[tuple] = []
    while threshold >= 0:
        keys = [k for k, e in exposures.items() if e >= threshold]
        if keys:
            break
        threshold -= 1
    if not keys:
        return []

    # One representative row per cell: the MOST RECENT one. A cell's
    # newest frame is the closest thing the deck has to what that place
    # looks like now, and recency is the third sense of "frontier".
    picked: dict[tuple, ExperienceRow] = {}
    for key in keys:
        picked[key] = max(index.rows_by_cell[key], key=lambda r: r.tick)

    order = sorted(picked)
    positions = np.array([picked[k].position for k in order], dtype=np.float64)
    scenes = [picked[k].scene for k in order]
    if anchor is None:
        origin = np.array([r.position for r in rows],
                          dtype=np.float64).mean(axis=0)
    else:
        origin = np.asarray(anchor, dtype=np.float64)[:positions.shape[1]]

    units = "state"
    euclidean = np.linalg.norm(positions - origin[None, :], axis=1)
    depth = euclidean
    # Cross-scene the anchor centroid is a mixture of coordinate frames
    # and its distance means nothing, learned or not. One scene at a time
    # is the only honest reading, so the metric is used only then.
    if scene is not None and metric is not None \
            and getattr(metric, "ready", False):
        try:
            scene_ids = metric.scene_ids(scenes)
            learned = metric.distance(
                np.repeat(origin[None, :], len(order), axis=0),
                scene_ids, positions, scene_ids)
            learned = np.asarray(learned, dtype=np.float64)
            if np.isfinite(learned).all():
                depth, units = learned, "decisions"
        except Exception:
            pass
    depth = np.asarray(depth, dtype=np.float64).copy()
    depth[~np.isfinite(depth)] = 0.0

    # Deterministic tie-break: whole runs of cells share a depth and a
    # visit count, and taking them in key order would return one
    # contiguous stretch of one trajectory instead of a spread along the
    # edge (the same defect the novelty setter's shuffle-before-sort
    # fixes).
    jitter = np.random.default_rng(seed).random(len(order)) * 1e-9
    scored = sorted(
        range(len(order)),
        key=lambda i: (-(depth[i] + jitter[i]),
                       len(index.rows_by_cell[order[i]])))
    kept_threshold = threshold
    return [
        FrontierCandidate(
            row=picked[order[i]], cell=order[i],
            exposure=index.exposure(order[i]),
            exposure_threshold=round(float(kept_threshold), 2),
            visits=len(index.rows_by_cell[order[i]]),
            depth=float(depth[i]), depth_units=units)
        for i in scored[:int(count)]]


def frontier_report(candidates: list[FrontierCandidate]) -> dict:
    """The numbers a run has to log so a blind frontier is visible.

    `depth_mean` is the tripwire the long run arms: THE MEAN DEPTH OF
    CHOSEN GOALS MUST NOT TREND DOWN. A goal supply whose depth falls is
    turning the agent round, whatever else the summary says.
    """

    if not candidates:
        return {"candidates": 0}
    depths = np.array([c.depth for c in candidates], dtype=np.float64)
    return {
        "candidates": len(candidates),
        "depth_units": candidates[0].depth_units,
        "depth_mean": round(float(depths.mean()), 2),
        "depth_max": round(float(depths.max()), 2),
        "depth_min": round(float(depths.min()), 2),
        "exposure_mean": round(float(np.mean(
            [c.exposure for c in candidates])), 2),
        "exposure_threshold": (candidates[0].exposure_threshold
                               if candidates else None),
        "visits_median": int(np.median([c.visits for c in candidates])),
    }


__all__ = [
    "FrontierCandidate",
    "FrontierIndex",
    "cell_of",
    "frontier_candidates",
    "frontier_report",
]
