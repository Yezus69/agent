"""Transfer probes measure the student alone and steer practice starts."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for entry in (REPO / "scripts" / "core", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import torch                                          # noqa: E402

from mind.agent_loop import MindAgent                 # noqa: E402
from mind.config import MindConfig                    # noqa: E402
from mind.mockworld import MockAdapter, MockFleet, NEUTRAL  # noqa: E402
from mind.trainer import Trainer, build_stack         # noqa: E402


def quiet(_message: str) -> None:
    pass


def _tiny(**overrides) -> MindConfig:
    base = dict(game="mock", n_envs=1, obs_size=64, seed=3, device="cpu",
                wm_deter=64, wm_stoch=8, wm_classes=8, wm_cnn_depth=16,
                wm_units=64, wm_horizon=5)
    base.update(overrides)
    return MindConfig(**base)


def test_probe_legs_disable_practice_bursts() -> None:
    """The probe's defining property at the act path: with burst
    exploration at certainty, a probing env still never bursts."""

    cfg = _tiny(expl_burst_eps=1.0)
    with tempfile.TemporaryDirectory() as tmp:
        stack = build_stack(cfg, torch.device("cpu"), Path(tmp),
                            eval_mode=False, log=quiet)
        adapter = MockAdapter()
        agent = MindAgent(cfg, stack.wm, stack.ac, stack.graph,
                          stack.director, adapter, torch.device("cpu"),
                          stack.novelty, stack.scenes, stack.potential,
                          managed=True)
        fleet = MockFleet(1, seed=3, obs=64)
        step = fleet.step([NEUTRAL])[0]
        agent.begin_episode(0, adapter.read(step.sample), frame=step.frame)
        agent.act(0, step.frame, step.sample)
        assert agent._burst[0][1] > 0, \
            "eps=1.0 must arm a burst on an ordinary practice decision"
        agent.reset_env(0)
        agent.set_probe(0, True)
        step = fleet.step([NEUTRAL])[0]
        agent.begin_episode(0, adapter.read(step.sample), frame=step.frame)
        for _ in range(10):
            step = fleet.step([NEUTRAL])[0]
            agent.act(0, step.frame, step.sample)
            assert agent._burst[0] == (0, 0), \
                "a probe leg must measure the student alone: no bursts"
        agent.set_probe(0, False)
        step = fleet.step([NEUTRAL])[0]
        agent.act(0, step.frame, step.sample)
        assert agent._burst[0][1] > 0, \
            "clearing the probe flag must restore practice bursts"
        fleet.close()
    print("PASS probe legs suppress bursts at the act path")


def test_frontier_legs_burst_harder() -> None:
    """A frontier leg multiplies the burst rate; a probe stays at zero
    even when flagged frontier."""

    cfg = _tiny(expl_burst_eps=0.2, expl_frontier_scale=5.0)
    with tempfile.TemporaryDirectory() as tmp:
        stack = build_stack(cfg, torch.device("cpu"), Path(tmp),
                            eval_mode=False, log=quiet)
        agent = MindAgent(cfg, stack.wm, stack.ac, stack.graph,
                          stack.director, MockAdapter(), torch.device("cpu"),
                          stack.novelty, stack.scenes, stack.potential,
                          managed=True)
        fleet = MockFleet(1, seed=5, obs=64)
        step = fleet.step([NEUTRAL])[0]
        agent.begin_episode(0, MockAdapter().read(step.sample),
                            frame=step.frame)
        agent.set_frontier_leg(0, True)
        # eps 0.2 * 5 = 1.0: the first decision must arm a burst.
        agent.act(0, step.frame, step.sample)
        assert agent._burst[0][1] > 0, "frontier scaling did not apply"
        agent.reset_env(0)
        agent.set_frontier_leg(0, True)
        agent.set_probe(0, True)
        step = fleet.step([NEUTRAL])[0]
        agent.begin_episode(0, MockAdapter().read(step.sample),
                            frame=step.frame)
        agent.act(0, step.frame, step.sample)
        assert agent._burst[0] == (0, 0), \
            "a probe must stay burst-free even on a frontier start"
        fleet.close()
    print("PASS frontier legs burst harder")


def test_probe_legs_run_student_alone_and_feed_the_spawn_bias() -> None:
    cfg = MindConfig(
        game="mock", n_envs=2, obs_size=64, seed=11, device="cpu",
        wm_deter=64, wm_stoch=8, wm_classes=8, wm_cnn_depth=16,
        wm_units=64, wm_horizon=5,
        # No learner updates: this test watches the leg lifecycle only.
        prefill_ticks=10 ** 9,
        episode_max_ticks=40, probe_every_legs=3, probe_spawn_boost=0.4,
        checkpoint_every_ticks=10 ** 9, log_every_ticks=200)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        fleet = MockFleet(cfg.n_envs, seed=cfg.seed, obs=cfg.obs_size)
        trainer = Trainer(cfg, out, fleet, MockAdapter(), resume=False,
                          log=quiet)
        trainer.run(minutes=30.0, max_vec_steps=700)

        probes = int(trainer.s.director.counters["probe_legs"])
        legs = int(trainer.s.director.counters["legs"])
        assert probes > 0, "no probe leg ever started"
        assert probes < legs, "probes must stay the exception, not the diet"
        # A probe still in flight when the run ends is started, not scored.
        scored = len(trainer.probe_results)
        if probes <= 20:
            assert probes - cfg.n_envs <= scored <= probes, (scored, probes)
        else:
            assert scored == 20, scored

        events = [json.loads(line) for line in
                  (out / "events.jsonl").read_text(encoding="ascii")
                  .splitlines()]
        probe_events = [e for e in events if e["kind"] == "probe"]
        # Only probes that ENDED during the run are scored.
        assert len(probe_events) >= probes - cfg.n_envs
        assert probe_events, "no probe outcome was ever scored"
        for event in probe_events:
            assert isinstance(event["crossed"], bool)
            assert 0.0 <= event["spawn_bias"] <= cfg.probe_spawn_boost
            assert 0.0 <= event["cross_rate"] <= 1.0
        bias = float(trainer.s.director.spawn_bias)
        assert 0.0 <= bias <= cfg.probe_spawn_boost
        rate = sum(trainer.probe_results) / len(trainer.probe_results)
        # Semantic, not an echo of the implementation's formula: with no
        # probe ever crossing, the bias must sit at its full boost; any
        # success must pull it strictly below.
        if not any(trainer.probe_results):
            assert abs(bias - cfg.probe_spawn_boost) < 1e-9, (
                "every probe failed, yet the spawn bias is not at full "
                "boost")
        else:
            assert bias < cfg.probe_spawn_boost, (
                "a crossed probe must pull the spawn bias below the "
                "full boost")

        # No probe leg may leave its student-alone flag behind.
        for env in range(cfg.n_envs):
            assert trainer.probing[env] == trainer.agent._probe[env]
        print(f"PASS probes ran student-alone and fed the bias "
              f"({probes} probes / {legs} legs, cross_rate={rate:.2f}, "
              f"spawn_bias={bias:.2f})")


if __name__ == "__main__":
    test_probe_legs_disable_practice_bursts()
    test_frontier_legs_burst_harder()
    test_probe_legs_run_student_alone_and_feed_the_spawn_bias()
    print("ALL PASS mind probe")
