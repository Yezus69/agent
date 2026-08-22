"""GOLDEN — mind.evaluate: the sealed fresh-boot protocol. CPU-only, no
emulator, no torch. The fakes below script a tiny world whose events are
KNOWN, so every metric-v2 claim is checked against a hand-computed
number: teleports (death respawn, scene warp, console restart) must not
pay as travel, deaths must count once per rising edge, seeds must seal,
and eval.json must be the report exactly.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import numpy as np  # noqa: E402

from mind.config import MindConfig  # noqa: E402
from mind.evaluate import DISCLOSURE, NEUTRAL, evaluate  # noqa: E402
from rl.adapter import GameState  # noqa: E402
from rl.ring2 import Ring2Sample  # noqa: E402
from sm64rl.env.actions import FactoredAction  # noqa: E402

TICKS = 30


# ---------------------------------------------------------------------------
# inline fakes (never import sibling mind modules that are not the lead's)
# ---------------------------------------------------------------------------

class FakeScript:
    """Reset script: hands over after N act() decisions; can fail once."""

    def __init__(self, handover_after=3, fail_first=False):
        self.handover_after = handover_after
        self.fail_first = fail_first
        self.attempt = 0
        self.done = False
        self.failed = False
        self.ticks = 0
        self.seed = None

    def reset(self):
        self.attempt += 1
        self.done = False
        self.failed = False
        self.ticks = 0

    def act(self, state):
        self.ticks += 1
        if self.fail_first and self.attempt == 1 and self.ticks >= 2:
            self.failed = True
        elif self.ticks >= self.handover_after:
            self.done = True
        return NEUTRAL


class FakeAdapter:
    """MockAdapter-like trivial adapter (design section 13 duck type)."""

    name = "fake"
    counter_names = ("stars",)
    channel_names = ("x", "y", "z")
    policy_action_mask = {"Start": 0}

    def __init__(self, scripts):
        self._scripts = list(scripts)

    def read(self, sample):
        return GameState(
            valid=sample.valid,
            position=(sample.x, sample.y, sample.z),
            counters=(sample.star_count,),
            scene=(sample.level_id, sample.area_id),
            alive=not sample.is_death_anim,
            frozen=sample.is_paused,
            in_world=True)

    def new_reset_script(self, cfg):
        return self._scripts.pop(0)


class FakeStep:
    __slots__ = ("frame", "sample", "restarted")

    def __init__(self, frame, sample, restarted=False):
        self.frame = frame
        self.sample = sample
        self.restarted = restarted


class FakeFleet:
    """Two scripted envs; the world advances ONLY on non-neutral stick,
    so reset-phase decisions (NEUTRAL) leave the timeline untouched and
    every event lands at a known play decision k.

    e0 (the gauntlet): walks +10/k for k=1..10; k=11 DIES teleported to
    x=5000 (death anim through k=13); k=14 respawns at x=10 and walks to
    x=70 by k=20; k=21 warps to scene (5,1) at x=50010 and walks to
    x=50100 by k=30; the star counter rises at k=25.
    e1 (the walker): +10/k, one console restart eating its 5th decision.
    """

    def __init__(self, size=2):
        self.size = size
        self.t = 0
        self.envs = [self._fresh(i) for i in range(size)]

    def _fresh(self, i):
        return {"x": 0.0, "scene": (16, 1), "stars": 0, "k": 0,
                "dead": False, "restart_at": 5 if i == 1 else None}

    def _frame(self, i):
        return np.full((16, 16, 3), (i * 37 + self.t) % 251, dtype=np.uint8)

    def _sample(self, env):
        return Ring2Sample(
            valid=True, native_frame=self.t, level_id=env["scene"][0],
            area_id=env["scene"][1], star_count=env["stars"],
            x=env["x"], y=0.0, z=0.0, is_paused=False,
            is_death_anim=env["dead"], game_complete=False)

    def _advance(self, i, env):
        k = env["k"]
        if i == 0:
            if k <= 10:
                env["x"] += 10.0
            elif k == 11:
                env["x"] = 5000.0      # the death TELEPORT
                env["dead"] = True
            elif k in (12, 13):
                pass                   # death anim holds
            elif k == 14:
                env["dead"] = False
                env["x"] = 10.0        # respawn teleport back
            elif k <= 20:
                env["x"] += 10.0
            elif k == 21:
                env["scene"] = (5, 1)  # the scene-warp TELEPORT
                env["x"] = 50010.0
            else:
                env["x"] += 10.0
            if k == 25:
                env["stars"] = 1
        else:
            env["x"] += 10.0

    def step(self, actions):
        assert len(actions) == self.size
        self.t += 1
        out = []
        for i, action in enumerate(actions):
            env = self.envs[i]
            moving = action.stick_index != 0
            if moving and env["restart_at"] is not None \
                    and env["k"] + 1 == env["restart_at"]:
                self.envs[i] = self._fresh(i)
                self.envs[i]["restart_at"] = None   # one-shot
                out.append(FakeStep(None, Ring2Sample.missing(), True))
                continue
            if moving:
                env["k"] += 1
                self._advance(i, env)
            out.append(FakeStep(self._frame(i), self._sample(env), False))
        return out


class FakeAgent:
    """Black-box agent: fixed non-neutral action, draws from the sealed
    rng so seed sealing is observable, records every contract call."""

    def __init__(self):
        self.reset_calls = []
        self.begin_calls = []
        self.act_counts = {}
        self.rng_draws = []

    def reset_env(self, env):
        self.reset_calls.append(env)

    def begin_episode(self, env, state, frame=None):
        assert state.valid and state.in_world
        # the protocol hands the handover frame along so the leg-start
        # state can carry its VIEW (L-58's refusal needs it; L-79)
        assert frame is not None and frame.dtype == np.uint8
        self.begin_calls.append((env, tuple(state.scene)))

    def act(self, env, frame, sample, rng):
        assert frame is not None and frame.dtype == np.uint8
        assert isinstance(sample, Ring2Sample) and sample.valid
        self.rng_draws.append((env, int(rng.integers(0, 1_000_000))))
        self.act_counts[env] = self.act_counts.get(env, 0) + 1
        return FactoredAction(stick_index=2, a=False, b=False, z=False,
                              start=False, c_index=0)


def run_once(out_dir, seed=21, film=False):
    # stride pinned HERE: this suite tests the stride MECHANISM, and a
    # default that moves for the practice film (cfg.film_stride went
    # 3 -> 5) must not silently rewrite an arithmetic assertion.
    cfg = MindConfig(film_stride=3)
    agent = FakeAgent()
    adapter = FakeAdapter([FakeScript(handover_after=3),
                           FakeScript(handover_after=3, fail_first=True)])
    fleet = FakeFleet(2)
    report = evaluate(cfg, agent, adapter, fleet, Path(out_dir), TICKS,
                      seed, log=lambda *a, **k: None, film=film,
                      checkpoint="fake-tag")
    return report, agent


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------

def test_schema() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        report, _ = run_once(tmp)
    assert set(report) == {"module", "rows", "aggregate", "protocol"}
    assert len(report["rows"]) == 2
    # L-79: `places` (tolerant view clusters) is the locomotion
    # instrument; the telemetry displacement numbers ride as RECORD
    # cross-checks only.
    row_keys = {"env", "reached_world", "decisions", "restarts",
                "places", "revisit_ratio", "scenes_visited",
                "stars", "deaths", "scene_entries",
                "max_displacement", "path_length",
                "first_scene_displacement"}
    for row in report["rows"]:
        assert set(row) == row_keys
    agg = report["aggregate"]
    assert set(agg) == {
        "stars_total", "scene_entries_total", "envs_with_second_scene",
        "ci90_second_scene_rate", "scenes_total", "deaths_total",
        "median_places", "iqr_places", "ci90_median_places",
        "telemetry_record"}
    assert set(agg["telemetry_record"]) == {
        "median_max_displacement", "iqr_max_displacement",
        "median_path_length", "iqr_path_length"}
    ci = agg["ci90_median_places"]
    assert isinstance(ci, list) and len(ci) == 2 and ci[0] <= ci[1]
    proto = report["protocol"]
    assert proto["seed"] == 21 and proto["ticks"] == TICKS
    assert proto["envs"] == 2 and proto["checkpoint"] == "fake-tag"
    assert proto["stopped"] is False
    assert proto["disclosure"] == DISCLOSURE
    assert DISCLOSURE == "fresh-boot, sealed seeds, no savestates, no VLM"
    print("PASS schema")


def test_displacement_excludes_teleports() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        report, _ = run_once(tmp)
    e0 = report["rows"][0]
    # segments: k1..10 disp 90 | death teleport to 5000 EXCLUDED |
    # k14..20 disp 60 | scene warp to 50010 breaks the segment |
    # k21..30 disp 90. The teleports would have scored 4900+ / 49900+.
    assert e0["max_displacement"] == 90.0, e0
    assert e0["path_length"] == 240.0, e0        # 90 + 60 + 90
    assert e0["scenes_visited"] == ["16-1", "5-1"]
    assert e0["stars"] == 1
    # L-79: places are tolerant VIEW clusters counted from the frames
    # (the fake fleet's frames drift, so multiple places mint); death
    # rows (alive=False) never assign one.
    assert e0["places"] >= 2, e0
    assert 0.0 <= e0["revisit_ratio"] < 1.0
    assert e0["reached_world"] is True and e0["decisions"] == TICKS
    assert e0["restarts"] == 0
    e1 = report["rows"][1]
    # 4 decisions before the restart (disp 30), restart marker breaks the
    # segment, 26 after (disp 250): the reboot never pays as travel.
    assert e1["max_displacement"] == 250.0, e1
    assert e1["path_length"] == 280.0, e1        # 30 + 250
    assert e1["restarts"] == 1 and e1["deaths"] == 0
    assert e1["decisions"] == TICKS
    assert e1["places"] >= 1, e1
    agg = report["aggregate"]
    assert agg["stars_total"] == 1 and agg["deaths_total"] == 1
    assert agg["scenes_total"] == 3
    assert agg["median_places"] is not None
    print("PASS displacement excludes teleports; places count from frames")


def test_deaths_are_rising_edges() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        report, _ = run_once(tmp)
    # e0's death anim spans k=11..13 (three alive=False rows) and must
    # count exactly ONE death; per-row counting would say three.
    assert report["rows"][0]["deaths"] == 1
    print("PASS deaths are rising edges")


def test_agent_contract() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        _, agent = run_once(tmp)
    # exactly TICKS landed play decisions per env; e1's decision eaten by
    # the console restart was called but dropped (never gameplay)
    assert agent.act_counts[0] == TICKS
    assert agent.act_counts[1] == TICKS + 1
    # begin_episode only at handover: e0 once; e1 at both handovers
    assert agent.begin_calls == [(0, (16, 1)), (1, (16, 1)), (1, (16, 1))]
    # reset_env at every handover plus at the restart itself
    assert sorted(agent.reset_calls) == [0, 1, 1, 1]
    print("PASS agent contract")


def test_determinism_sealed_seeds() -> None:
    with tempfile.TemporaryDirectory() as tmp_a, \
            tempfile.TemporaryDirectory() as tmp_b:
        report_a, agent_a = run_once(tmp_a, seed=21)
        report_b, agent_b = run_once(tmp_b, seed=21)
    report_a["protocol"].pop("date")
    report_b["protocol"].pop("date")
    assert report_a == report_b
    assert agent_a.rng_draws == agent_b.rng_draws   # sealed per-env rngs
    assert len({d for _, d in agent_a.rng_draws}) > 1
    print("PASS determinism sealed seeds")


def test_eval_json_written() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        report, _ = run_once(tmp)
        text = (Path(tmp) / "eval.json").read_text(encoding="ascii")
    assert json.loads(text) == report
    print("PASS eval.json written")


def test_stop_file_honored() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        (out / "STOP").write_text("halt", encoding="ascii")
        report, agent = run_once(tmp)
    assert report["protocol"]["stopped"] is True
    assert all(not r["reached_world"] for r in report["rows"])
    assert all(r["decisions"] == 0 for r in report["rows"])
    assert agent.act_counts == {}
    print("PASS stop file honored")


def test_film_frames_at_stride() -> None:
    which = shutil.which
    shutil.which = lambda name: None    # no mp4 assembly in tests
    try:
        with tempfile.TemporaryDirectory() as tmp:
            run_once(tmp, film=True)
            for env in range(2):
                jpgs = sorted(
                    (Path(tmp) / "frames" / f"e{env:02d}").glob("f*.jpg"))
                # 30 decisions at stride 3 -> played 1,4,...,28 = 10 frames
                assert len(jpgs) == 10, (env, len(jpgs))
                assert jpgs[0].name == "f00001.jpg"
            assert not list(Path(tmp).glob("*.mp4"))
    finally:
        shutil.which = which
    print("PASS film frames at stride")


if __name__ == "__main__":
    test_schema()
    test_displacement_excludes_teleports()
    test_deaths_are_rising_edges()
    test_agent_contract()
    test_determinism_sealed_seeds()
    test_eval_json_written()
    test_stop_file_honored()
    test_film_frames_at_stride()
    print("ALL PASS mind evaluate")
