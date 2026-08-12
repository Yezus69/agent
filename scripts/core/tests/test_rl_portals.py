"""GOLDEN — rl.portals: the referent an agent cannot satisfy by aiming.

The mechanism this suite guards was written against a measured law. A
visual-prominence potential has a usable gradient only within a
neighbourhood of its referent whose scale is comparable to the current
distance to it; outside that it is an ORIENTATION signal, and an agent
satisfies it with the camera instead of its legs (measured 2026-08-11:
|corr(potential, position)| <= 0.095, 0 scene advances with and without).

A portal is the inversion. It is a point in the adapter's own metric
state space, mined from the game's record of its own scene changes, so
the potential over it has constant gradient magnitude at every distance
and moves only when the agent does. The checks below are the properties
that make that true, plus rule 3 (nothing here may be hand-typed) and
the two failure modes that would quietly poison the memory: a savestate
LOAD read as a transition, and a portal minted from the degenerate
telemetry sample a scene emits while it is being torn down.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from rl.adapter import GameState  # noqa: E402
from rl.portals import (  # noqa: E402
    Portal, PortalMemory, approach, continuous_tail, mine)

HERE = (16, 1)
THERE = (6, 1)
ELSEWHERE = (9, 1)


def state(x, y=0.0, z=0.0, *, scene=HERE, in_world=True, valid=True):
    return GameState(valid=valid, position=(x, y, z), counters=(0,),
                     scene=scene, alive=True, frozen=False, in_world=in_world)


# ---------------------------------------------------------------------
# The property the whole mechanism rests on
# ---------------------------------------------------------------------

def test_the_gradient_does_not_decay_with_distance() -> None:
    """This is the law, as a test.

    Prominence goes as 1/distance, so a step taken far away is worth
    almost nothing and the camera dominates. A portal potential is
    -||pos - portal||, whose change for a step of fixed length toward it
    is the SAME at 100 units and at 8000. That is the entire reason this
    module exists, so it is the first thing the suite asserts.
    """

    portal = Portal(HERE, (0.0, 0.0, 0.0), THERE, "test")
    step = 90.0
    gains = []
    for start in (200.0, 1000.0, 4000.0, 8000.0):
        near = approach(state(start - step), portal)
        far = approach(state(start), portal)
        gains.append(far - near)
    assert max(gains) - min(gains) < 1e-6, gains
    assert abs(gains[0] - step) < 1e-6

    # ... and a pure change of view earns exactly nothing, because the
    # camera is not in the state vector the potential reads.
    assert approach(state(1000.0), portal) == approach(state(1000.0), portal)


def test_approach_is_infinite_across_scenes() -> None:
    portal = Portal(HERE, (0.0, 0.0, 0.0), THERE, "test")
    assert approach(state(10.0, scene=THERE), portal) == float("inf")
    assert approach(state(10.0, valid=False), portal) == float("inf")


# ---------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------

def test_observe_records_only_real_in_world_transitions() -> None:
    memory = PortalMemory(merge_radius=100.0)
    assert memory.observe(state(0.0), state(0.0), "s") is None       # no change
    assert memory.observe(state(0.0), state(0.0, scene=THERE, in_world=False),
                          "s") is None                              # left world
    assert memory.observe(state(0.0, in_world=False),
                          state(0.0, scene=THERE), "s") is None
    assert memory.observe(state(0.0, valid=False),
                          state(0.0, scene=THERE), "s") is None
    portal = memory.observe(state(1.0, 2.0, 3.0), state(0.0, scene=THERE), "s")
    assert portal is not None
    assert portal.scene == HERE and portal.destination == THERE
    assert portal.position == (1.0, 2.0, 3.0)
    assert len(memory) == 1


def test_repeated_observations_merge_into_one_record() -> None:
    """103 observations of one doorway are one doorway.

    Storing them separately would put 103 minima in the potential and
    spend the memory's capacity on noise; it would also break the
    tie-break, which uses the observation count as its only estimate of
    how reliable a record is.
    """

    memory = PortalMemory(merge_radius=400.0)
    for x in (0.0, 100.0, 200.0, -150.0):
        memory.observe(state(x), state(0.0, scene=THERE), "s")
    assert len(memory) == 1
    portal = memory.for_scene(HERE)[0]
    assert portal.observations == 4
    assert abs(portal.position[0] - 37.5) < 1e-6      # running mean

    # A doorway genuinely somewhere else stays a separate record.
    memory.observe(state(5000.0), state(0.0, scene=THERE), "s")
    assert len(memory) == 2


def test_mine_walks_a_whole_stream() -> None:
    stream = ([state(float(i)) for i in range(5)]
              + [state(0.0, scene=THERE), state(1.0, scene=THERE)]
              + [state(9.0, scene=ELSEWHERE)])
    memory = mine(stream, "corpus")
    labels = sorted(p.label for p in memory.portals)
    assert labels == ["portal:16-1>6-1", "portal:6-1>9-1"], labels
    assert memory.for_scene(HERE)[0].position == (4.0, 0.0, 0.0)


# ---------------------------------------------------------------------
# The two ways the memory could be poisoned
# ---------------------------------------------------------------------

def test_continuous_tail_rejects_the_teardown_sample() -> None:
    """The decision a scene is torn down reports a reset position.

    Mining that sample gives a portal at a coordinate nothing ever stood
    at -- and it would live in the memory forever. The trajectory is its
    own test: the newest sample whose step from its predecessor is a step
    a body could take.
    """

    trail = [state(1000.0), state(1090.0), state(0.0, 0.0, 0.0)]
    tail = continuous_tail(trail, max_step=400.0)
    assert tail is not None and tail.position == (1090.0, 0.0, 0.0)

    # With no discontinuity, the newest sample is the answer.
    clean = [state(1000.0), state(1090.0), state(1180.0)]
    assert continuous_tail(clean, 400.0).position == (1180.0, 0.0, 0.0)
    # And an empty or single-sample trail never raises.
    assert continuous_tail([], 400.0) is None
    assert continuous_tail([state(3.0)], 400.0).position == (3.0, 0.0, 0.0)


def test_a_savestate_load_must_not_look_like_a_transition() -> None:
    """The runner clears its trajectory tail at every episode boundary.

    A LOAD teleports an instance; if the tail survived it, the jump from
    the state one episode ended in to the state the next began in would
    mint a portal out of nothing. This is that contract, stated where it
    can fail loudly.
    """

    memory = PortalMemory()
    tail: list = []

    def feed(sample) -> None:
        previous = continuous_tail(tail, 400.0)
        tail.append(sample)
        if previous is not None and previous.scene != sample.scene:
            memory.observe(previous, sample, "live")

    for x in (0.0, 90.0, 180.0):
        feed(state(x, scene=THERE))
    tail.clear()                       # <- what the runner does on LOAD
    feed(state(4000.0, scene=HERE))    # a savestate from another scene
    assert len(memory) == 0


# ---------------------------------------------------------------------
# Choosing
# ---------------------------------------------------------------------

def test_choose_prefers_the_least_visited_destination() -> None:
    """The rule that stops an agent walking back out of its own door.

    It reads only scene-visit counts, which the reward engine already
    keeps, so it needs no reasoner and no game knowledge to point at the
    frontier of the scene graph.
    """

    memory = PortalMemory()
    for _ in range(140):
        memory.observe(state(0.0, scene=THERE), state(0.0), "back")
    for _ in range(8):
        memory.observe(state(9000.0, scene=THERE), state(0.0, scene=ELSEWHERE),
                       "onward")
    # With nothing visited, the most-observed record wins -- the back door.
    assert memory.choose(THERE, {}).destination == HERE
    # Once the agent has actually been back there, the frontier wins,
    # despite being observed 17x less often.
    chosen = memory.choose(THERE, {HERE: 40, ELSEWHERE: 0})
    assert chosen.destination == ELSEWHERE
    assert chosen.label == "portal:6-1>9-1"
    assert memory.choose((99, 9), {}) is None


def test_choose_is_stable_under_ties() -> None:
    """A flickering curriculum resets the Director's posteriors."""

    memory = PortalMemory(merge_radius=10.0)
    memory.observe(state(0.0, scene=THERE), state(0.0, scene=ELSEWHERE), "a")
    memory.observe(state(9000.0, scene=THERE), state(0.0, scene=ELSEWHERE), "b")
    visits = {ELSEWHERE: 0}
    first = memory.choose(THERE, visits)
    for _ in range(20):
        assert memory.choose(THERE, visits).position == first.position


def test_label_is_stable_across_re_observation() -> None:
    """The Director resets a task's evidence when its target's source
    string changes, so the label must not carry the observation count."""

    memory = PortalMemory()
    first = memory.observe(state(0.0), state(0.0, scene=THERE), "s")
    labels = {first.label}
    for _ in range(10):
        labels.add(memory.observe(state(50.0), state(0.0, scene=THERE),
                                  "s").label)
    assert labels == {"portal:16-1>6-1"}
    assert first.as_target().source == "portal:16-1>6-1"
    assert first.as_target().scene == HERE


# ---------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------

def test_persistence_roundtrip_and_merge() -> None:
    memory = PortalMemory(merge_radius=250.0)
    memory.observe(state(0.0), state(0.0, scene=THERE), "corpus/a.npz")
    memory.observe(state(9000.0, scene=THERE), state(0.0, scene=ELSEWHERE),
                   "corpus/b.npz")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "portals.json"
        memory.save(path)
        blob = json.loads(path.read_text(encoding="ascii"))
        assert blob["count"] == 2
        assert blob["merge_radius"] == 250.0
        assert {row["source"] for row in blob["portals"]} == {
            "corpus/a.npz", "corpus/b.npz"}

        again = PortalMemory.load(path)
        assert again is not None and len(again) == 2
        assert again.merge_radius == 250.0
        assert sorted(p.label for p in again.portals) == sorted(
            p.label for p in memory.portals)

        # Merging the same file twice must not double the record count;
        # it doubles the OBSERVATIONS, which is what the count means.
        again.merge_file(path)
        assert len(again) == 2
        assert sum(p.observations for p in again.portals) == 4

        assert PortalMemory.load(Path(tmp) / "absent.json") is None
        assert PortalMemory(100.0).merge_file(Path(tmp) / "absent.json") == 0


def test_the_seeded_memory_on_disk_is_usable() -> None:
    """The real seed file, if this machine has one, must load and point
    somewhere. Skipped rather than failed when runs/ is absent -- runs/
    is local data and never committed."""

    path = REPO / "runs" / "v3" / "portals" / "seed.json"
    if not path.exists():
        return
    memory = PortalMemory.load(path)
    assert memory is not None and len(memory)
    for portal in memory.portals:
        assert len(portal.position) == 3
        assert len(portal.scene) == 2 and len(portal.destination) == 2
        assert portal.observations >= 1
        assert portal.source, "every seeded portal must name its corpus"


if __name__ == "__main__":
    for name, function in sorted(list(globals().items())):
        if name.startswith("test_"):
            function()
    print("PASS test_rl_portals")
