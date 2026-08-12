"""Portal memory: the places where the world has ever been seen to change.

GAME-AGNOSTIC. Nothing here knows a game, a door, or a level.

THE ROAD HERE, because the negative result is the design.

  The previous mechanism asked a reasoner WHERE TO GO and turned its
  answer into a visual-prominence potential over pixels. It was measured
  and killed: prominence goes as 1/distance, so far from the referent the
  gradient is smaller than the swing from turning the camera, and the
  policy satisfied the reward by AIMING instead of walking
  (|corr(potential, position)| <= 0.095 over 1741 frames; with/without
  comparison 0 scene advances vs 0, exploration halved). The law that
  came out of it:

    a visual signal at distance is an ORIENTATION signal; the next
    mechanism needs a term that pays for LOCOMOTION, or a referent that
    grows as the agent moves.

  This module is the inversion of that question. Instead of asking a
  reasoner where to go, it asks THE GAME where it has ever changed. The
  adapter already declares a discrete scene channel. Whenever that
  channel changes between two consecutive decisions -- in this run, in a
  previous run, in any logged experience at all -- the state the agent
  was standing in one decision earlier is a PORTAL: a place from which
  the world is known to become somewhere else.

  A portal is a point in the adapter's own metric state space, so the
  potential over it,

      Phi(s) = -|| pos(s) - pos(portal) || / scale

  has a gradient of constant magnitude at EVERY distance, points along
  the ground, and cannot be moved one inch by the camera. It pays for
  locomotion and for nothing else. That is the law's first branch, taken
  literally.

WHY THIS IS NOT A HAND-WRITTEN WAYPOINT (rule 3). Nobody types a
coordinate. A portal is mined by generic code from the game's own
telemetry record of its own state changes, exactly as a savestate ring is
mined from the agent's own play. The mechanism needs the scene channel
and the position channels and nothing else, so it moves to a second game
with the adapter and no edits here.

THE COLD START, stated honestly. An empty portal memory has no gradient:
the very first portal in a game's record has to be found some other way
(the displacement ratchet in rl.reward pays for going far, which is how
you find one; count-based novelty is the other half). Once ONE is found
the memory compounds forever, because entering a new scene is exactly the
event that mints the next scene's portals. Seeding the memory from
already-logged experience is therefore an accelerant, never a
requirement, and a run that does it must say so -- see
rl/seed_portals.py, which writes the provenance of every seeded record.

WHICH PORTAL TO CHASE. Given several portals out of one scene, prefer the
one whose DESTINATION the agent has entered fewest times. That rule is
game-generic (it reads only the scene-visit counts the reward engine
already keeps), it automatically declines to walk back out of the door
the agent just came in, and it points at the frontier of the scene graph.
A reasoner may break ties by naming destinations and binding an elicited
objective to them -- naming and binding are its measured strengths -- but
the mechanism does not need it to function.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from rl.adapter import GameState
from rl.reward import Target, distance


@dataclass(frozen=True, slots=True)
class Portal:
    """A place from which the discrete scene channel has been seen to change.

    `position` is the state ONE DECISION BEFORE the change: the last
    place the agent stood while still in `scene`. That is the doorstep,
    not the doorway -- the transition itself is an action taken from
    here, never walkable space (findings.md), so the doorstep is the
    right thing to put a potential's minimum on.
    """

    scene: tuple[int, ...]
    position: tuple[float, ...]
    destination: tuple[int, ...]
    source: str
    observations: int = 1

    @property
    def key(self) -> tuple:
        return (self.scene, self.destination)

    def as_target(self) -> Target:
        return Target(position=self.position, scene=self.scene,
                      source=self.label)

    @property
    def label(self) -> str:
        """Stable identity. Deliberately free of the observation count.

        The Director resets a task's posterior whenever its target's
        source string changes, so a label that moved every time a portal
        was re-observed would throw away the evidence it was gathering.
        """

        return "portal:" + "-".join(str(int(v)) for v in self.scene) + \
            ">" + "-".join(str(int(v)) for v in self.destination)

    def meta(self) -> dict:
        return {"scene": [int(v) for v in self.scene],
                "position": [float(v) for v in self.position],
                "destination": [int(v) for v in self.destination],
                "source": self.source, "observations": int(self.observations)}

    @classmethod
    def from_meta(cls, meta: dict) -> "Portal":
        return cls(
            scene=tuple(int(v) for v in meta["scene"]),
            position=tuple(float(v) for v in meta["position"]),
            destination=tuple(int(v) for v in meta["destination"]),
            source=str(meta.get("source", "unknown")),
            observations=int(meta.get("observations", 1)),
        )


class PortalMemory:
    """Every portal ever observed, merged by proximity, persisted to disk.

    Merging matters: 103 observations of one doorway are one doorway, and
    a memory that stored them separately would put 103 minima in the
    potential and spend its capacity on noise. Two observations of the
    same (scene -> destination) within `merge_radius` become one record
    at their running mean, with the count carried -- which doubles as the
    reliability estimate used to break ties.
    """

    __slots__ = ("merge_radius", "_by_key")

    def __init__(self, merge_radius: float = 400.0) -> None:
        if not (merge_radius > 0):
            raise ValueError("merge radius must be positive")
        self.merge_radius = float(merge_radius)
        # (scene, destination) -> list[Portal]; several distinct doorways
        # may lead to the same place, so this is a list, not one record.
        self._by_key: dict[tuple, list[Portal]] = {}

    def __len__(self) -> int:
        return sum(len(rows) for rows in self._by_key.values())

    @property
    def portals(self) -> list[Portal]:
        rows: list[Portal] = []
        for group in self._by_key.values():
            rows.extend(group)
        return rows

    # -- recording ------------------------------------------------------
    def add(self, portal: Portal) -> Portal:
        """Record one portal, merging it into a near-enough neighbour."""

        group = self._by_key.setdefault(portal.key, [])
        for index, known in enumerate(group):
            if len(known.position) != len(portal.position):
                continue
            if distance(known.position, portal.position) > self.merge_radius:
                continue
            total = known.observations + portal.observations
            merged = Portal(
                scene=known.scene,
                position=tuple(
                    (a * known.observations + b * portal.observations) / total
                    for a, b in zip(known.position, portal.position)),
                destination=known.destination,
                source=known.source,
                observations=total)
            group[index] = merged
            return merged
        group.append(portal)
        return portal

    def observe(self, previous: GameState, current: GameState,
                source: str) -> Portal | None:
        """Record the transition previous -> current, if there was one.

        Returns the portal (possibly merged) or None. Only in-world
        states on both sides count: leaving the world entirely is a
        game-over, not a place.
        """

        if previous is None or current is None:
            return None
        if not (previous.valid and current.valid):
            return None
        if not (previous.in_world and current.in_world):
            return None
        if previous.scene == current.scene or not previous.scene:
            return None
        if not previous.position:
            return None
        return self.add(Portal(scene=tuple(previous.scene),
                               position=tuple(previous.position),
                               destination=tuple(current.scene),
                               source=source))

    # -- querying -------------------------------------------------------
    def for_scene(self, scene) -> list[Portal]:
        scene = tuple(scene)
        rows = [p for key, group in self._by_key.items() if key[0] == scene
                for p in group]
        return rows

    def scenes(self) -> list[tuple]:
        return sorted({key[0] for key in self._by_key})

    def choose(self, scene, visits: dict | None = None) -> Portal | None:
        """The portal out of `scene` worth practising, or None.

        Preference order, all of it generic:
          1. the least-visited DESTINATION -- the frontier of the scene
             graph, and the reason the agent does not simply walk back
             out of the door it came in through;
          2. then the most-observed portal -- observation count is the
             only reliability estimate available;
          3. then a stable tie-break on the label, so a run's curriculum
             does not flicker between two equally good doors.
        """

        rows = self.for_scene(scene)
        if not rows:
            return None
        visits = visits or {}

        def rank(portal: Portal) -> tuple:
            return (int(visits.get(portal.destination, 0)),
                    -int(portal.observations),
                    portal.label)

        return sorted(rows, key=rank)[0]

    def nearest(self, scene, position) -> Portal | None:
        """The closest portal out of `scene` to a position. Diagnostics."""

        rows = [p for p in self.for_scene(scene)
                if len(p.position) == len(position)]
        if not rows:
            return None
        return min(rows, key=lambda p: distance(p.position, position))

    # -- persistence -----------------------------------------------------
    def meta(self) -> dict:
        rows = sorted(self.portals, key=lambda p: (p.label, p.position))
        return {"merge_radius": self.merge_radius,
                "count": len(rows),
                "portals": [p.meta() for p in rows]}

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.meta(), indent=1), encoding="ascii")
        return path

    def merge_file(self, path: Path) -> int:
        """Absorb another memory from disk. Returns records read."""

        path = Path(path)
        if not path.exists():
            return 0
        blob = json.loads(path.read_text(encoding="ascii"))
        rows = blob.get("portals", [])
        for meta in rows:
            self.add(Portal.from_meta(meta))
        return len(rows)

    @classmethod
    def load(cls, path: Path, merge_radius: float | None = None) \
            -> "PortalMemory | None":
        path = Path(path)
        if not path.exists():
            return None
        blob = json.loads(path.read_text(encoding="ascii"))
        memory = cls(float(merge_radius if merge_radius is not None
                           else blob.get("merge_radius", 400.0)))
        for meta in blob.get("portals", []):
            memory.add(Portal.from_meta(meta))
        return memory


def mine(states, source: str, memory: PortalMemory | None = None) \
        -> PortalMemory:
    """Mine every scene transition out of one ordered stream of states.

    `states` is any iterable of GameState in decision order -- a live
    episode, a replayed log, a corpus. This is the whole extraction
    algorithm; everything corpus-specific belongs in the reader that
    produces the stream, never here.
    """

    memory = memory if memory is not None else PortalMemory()
    previous: GameState | None = None
    for state in states:
        if previous is not None:
            memory.observe(previous, state, source)
        if state is not None and state.valid:
            previous = state
    return memory


def dwell(states, scene) -> int:
    """How many consecutive recent decisions ended in `scene`.

    A scene occupied for one or two decisions is a state the game passed
    THROUGH while loading, not a place anything stood in, and a portal
    minted out of one is a coordinate on a loading screen. Requiring a
    minimum dwell is the generic form of that filter -- it names no game
    and no magic position value, only "you were actually there".
    """

    scene = tuple(scene)
    count = 0
    for state in reversed(list(states)):
        if state is None or not state.valid or tuple(state.scene) != scene:
            break
        count += 1
    return count


def continuous_tail(states, max_step: float) -> GameState | None:
    """The newest sample on the CONTINUOUS end of a trajectory.

    Telemetry can report a degenerate sample on the decision a scene is
    torn down -- the position channel is reset before the scene id is,
    which is exactly the decision a portal is read off. A portal minted
    from that sample is a coordinate nothing ever stood at, and it would
    sit in the memory forever.

    The trajectory is its own test, and a generic one: walk back from the
    newest sample to the first whose step from its predecessor is a step
    a body could have taken. No game knowledge, no magic value for
    "invalid" -- just continuity.
    """

    rows = [s for s in states if s is not None and s.valid and s.in_world]
    for index in range(len(rows) - 1, 0, -1):
        before, after = rows[index - 1], rows[index]
        if before.scene != after.scene:
            continue
        if len(before.position) != len(after.position):
            continue
        if distance(before.position, after.position) <= max_step:
            return after
    return rows[-1] if rows else None


def approach(state: GameState, portal: Portal) -> float:
    """Distance from a state to a portal, or inf when not comparable."""

    if not state.valid or tuple(state.scene) != portal.scene:
        return math.inf
    if len(state.position) != len(portal.position):
        return math.inf
    return distance(state.position, portal.position)


__all__ = ["Portal", "PortalMemory", "approach", "continuous_tail",
           "dwell", "mine"]
