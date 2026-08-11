"""GOLDEN — rl.games.sm64: the adapter's declarations and reset script.

The reset script is the plumbing every ring-1 claim depends on: if it
silently stops declaring "in world" too early, every claim run scores a
policy that is still watching a cutscene. Driven here on synthetic
telemetry so all of its branches -- world loss, pause, budget exhaustion
-- run without an emulator.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from rl.adapter import GameState, load_adapter  # noqa: E402
from rl.config import Config  # noqa: E402
from rl.games.sm64 import (  # noqa: E402
    FIRST_PLAYABLE_LEVEL, LEVEL_CASTLE_GROUNDS, LEVEL_TITLE, Sm64Adapter,
    random_action)
from rl.ring2 import Ring2Sample  # noqa: E402
from sm64rl.env.actions import FactoredAction  # noqa: E402

ADAPTER = Sm64Adapter()


def sample(level=LEVEL_TITLE, area=1, x=0.0, y=0.0, z=0.0, stars=0,
           death=False, paused=False) -> Ring2Sample:
    return Ring2Sample(True, 0, level, area, stars, x, y, z, paused, death,
                       False)


def title() -> GameState:
    return ADAPTER.read(sample())


def world(**kwargs) -> GameState:
    return ADAPTER.read(sample(level=LEVEL_CASTLE_GROUNDS, **kwargs))


def test_adapter_declarations() -> None:
    assert load_adapter("sm64").name == "sm64"
    try:
        load_adapter("nintendogs")
    except KeyError:
        pass
    else:
        raise AssertionError("unknown game resolved to an adapter")
    state = world(x=-1328.0, y=260.0, z=4664.0, stars=2)
    assert state.position == (-1328.0, 260.0, 4664.0)
    assert state.counters == (2,)
    assert state.scene == (LEVEL_CASTLE_GROUNDS, 1)
    assert state.in_world and state.alive and not state.frozen
    assert not title().in_world
    assert not ADAPTER.read(sample(level=FIRST_PLAYABLE_LEVEL - 1)).in_world
    assert ADAPTER.read(sample(level=FIRST_PLAYABLE_LEVEL)).in_world
    assert not ADAPTER.read(Ring2Sample.missing()).valid
    assert not world(death=True).alive
    assert world(paused=True).frozen
    assert Sm64Adapter.scene_name((LEVEL_CASTLE_GROUNDS, 1)) == "castle_grounds"
    assert Sm64Adapter.scene_name((LEVEL_TITLE, 1)) == "title"


def config(**kwargs) -> Config:
    return Config(reset_menu_budget_ticks=20, reset_prologue_ticks=10,
                  reset_settle_ticks=4, reset_post_ticks=3,
                  reset_max_ticks=200, **kwargs)


def test_reaches_the_world_and_dwells() -> None:
    script = ADAPTER.new_reset_script(config())
    for _ in range(8):
        action = script.act(title())
        assert isinstance(action, FactoredAction)
        assert not script.done
    # world appears: settle (4) + post (3) decisions before handing over
    ticks = 0
    while not script.done and ticks < 50:
        script.act(world(x=float(ticks)))
        ticks += 1
    assert script.done and not script.failed
    assert 6 <= ticks <= 10, ticks
    report = script.report()
    assert report["first_world_tick"] is not None
    assert report["menu_cycles"] == 0 and report["prologue_cycles"] == 0
    # once done it emits neutral for ever
    assert script.act(world()).as_native_controller() == (0, 0, 0)


def test_prologue_fallback_and_menu_recycle() -> None:
    script = ADAPTER.new_reset_script(config())
    for _ in range(45):          # 20 menu + 10 prologue + 20 menu
        script.act(title())
    report = script.report()
    assert report["prologue_cycles"] >= 1
    assert report["menu_cycles"] >= 1
    assert not script.done


def test_pause_is_released_during_settle() -> None:
    script = ADAPTER.new_reset_script(config())
    script.act(title())
    script.act(world())                      # -> SETTLE
    action = script.act(world(paused=True))  # paused: tap START
    assert action.as_dict()["Start"] is True
    assert not script.done


def test_world_loss_restarts_the_menu_escape() -> None:
    script = ADAPTER.new_reset_script(config())
    script.act(title())
    for _ in range(3):
        script.act(world())
    before = script.report()["menu_cycles"]
    script.act(title())                      # game over -> animated title
    assert script.report()["menu_cycles"] == before + 1
    assert not script.done and not script.failed


def test_budget_exhaustion_fails_loudly() -> None:
    script = ADAPTER.new_reset_script(config())
    for _ in range(400):
        script.act(title())
        if script.done:
            break
    assert script.failed and script.done
    assert script.ticks <= 201


def test_reset_is_reusable() -> None:
    script = ADAPTER.new_reset_script(config())
    for _ in range(400):
        script.act(title())
    assert script.failed
    script.reset()
    assert not script.failed and not script.done and script.ticks == 0


def test_random_action_covers_the_space() -> None:
    import numpy as np

    rng = np.random.default_rng(0)
    sticks, cs = set(), set()
    for _ in range(500):
        action = random_action(rng)
        row = action.as_dict()
        sticks.add(row["stick"])
        cs.add(row["C"])
    assert len(sticks) == 25 and len(cs) == 5


if __name__ == "__main__":
    for name, function in sorted(list(globals().items())):
        if name.startswith("test_"):
            function()
    print("PASS test_rl_reset")
